"""Tests for RouteTracker, CenterlineController, and StuckDetector."""

from __future__ import annotations

import math

import pytest

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.controller import (
    CenterlineController,
    LeadVehicleInfo,
    RouteTracker,
    StuckDetector,
    TrackMetrics,
    detect_lead_vehicle,
)
from gta_autopilot.main import _profile_cfg
from gta_autopilot.memory import NpcVehicle, VehicleState
from gta_autopilot.pwm import KeyboardPulseModulator


def test_cte_and_steering_sign_conventions() -> None:
    cfg = AutopilotConfig()
    poly = [(0.0, 0.0, 10.0), (50.0, 0.0, 10.0), (100.0, 0.0, 10.0)]
    tracker = RouteTracker(poly)
    ctrl = CenterlineController(cfg)

    # Car driving East (+X), 3m to the RIGHT (y = -3.0) of centerline -> should steer LEFT (u_steer > 0)
    st_right = VehicleState(
        in_vehicle=True, x=10.0, y=-3.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=10.0, speed_kmh=36.0, forward_speed_mps=10.0,
    )
    track = tracker.update(st_right, cfg)
    assert track.cte_m == pytest.approx(-3.0)
    assert track.alpha_rad > 0.0  # lookahead point is ahead and to the left
    cmd = ctrl.compute(st_right, track, dt_s=1 / 30.0)
    assert cmd.u_steer > 0.1  # steer LEFT (A)

    # Car 3m to the LEFT (y = +3.0) -> should steer RIGHT (u_steer < 0)
    st_left = VehicleState(
        in_vehicle=True, x=10.0, y=3.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=10.0, speed_kmh=36.0, forward_speed_mps=10.0,
    )
    track2 = tracker.update(st_left, cfg)
    assert track2.cte_m == pytest.approx(3.0)
    assert track2.alpha_rad < 0.0
    cmd2 = ctrl.compute(st_left, track2, dt_s=1 / 30.0)
    assert cmd2.u_steer < -0.1  # steer RIGHT (D)


def test_curvature_slows_target_speed_before_sharp_corner() -> None:
    cfg = AutopilotConfig(
        cruise_speed_kmh=70.0,
        min_corner_speed_kmh=22.0,
        max_lat_accel_mps2=6.0,
        speed_hysteresis_high_kmh=12.0,
    )
    # Straight 30m then sharp 90-degree turn
    poly = [
        (0.0, 0.0, 10.0),
        (25.0, 0.0, 10.0),
        (35.0, 0.0, 10.0),
        (42.0, 7.0, 10.0),
        (42.0, 35.0, 10.0),
    ]
    tracker = RouteTracker(poly)
    ctrl = CenterlineController(cfg)

    st = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=19.0, speed_kmh=68.4, forward_speed_mps=19.0,
    )
    track = tracker.update(st, cfg)
    assert track.curvature > 0.02
    cmd = ctrl.compute(st, track, dt_s=1 / 30.0)
    assert cmd.target_kmh < 50.0
    assert cmd.u_throttle < 0.0  # braking ahead of corner


def test_throttle_hysteresis_band() -> None:
    cfg = AutopilotConfig(
        cruise_speed_kmh=50.0,
        speed_hysteresis_low_kmh=3.0,
        speed_hysteresis_high_kmh=8.0,
    )
    poly = [(0.0, 0.0, 10.0), (200.0, 0.0, 10.0)]
    tracker = RouteTracker(poly)
    ctrl = CenterlineController(cfg)

    # Inside [target - 3, target + 8] -> coast (0.0)
    st_mid = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=50.0 / 3.6, speed_kmh=50.0, forward_speed_mps=50.0 / 3.6,
    )
    cmd_mid = ctrl.compute(st_mid, tracker.update(st_mid, cfg), dt_s=1 / 30.0)
    assert cmd_mid.u_throttle == 0.0

    # Below target - 3 -> gas > 0
    st_slow = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=30.0 / 3.6, speed_kmh=30.0, forward_speed_mps=30.0 / 3.6,
    )
    cmd_slow = ctrl.compute(st_slow, tracker.update(st_slow, cfg), dt_s=1 / 30.0)
    assert cmd_slow.u_throttle > 0.3


def test_coast_band_releases_gas_without_pressing_brake() -> None:
    cfg = AutopilotConfig(cruise_speed_kmh=60.0, speed_hysteresis_low_kmh=4.0, speed_hysteresis_high_kmh=24.0)
    poly = [(0.0, 0.0, 10.0), (200.0, 0.0, 10.0)]
    tracker = RouteTracker(poly)
    ctrl = CenterlineController(cfg)

    # 12 km/h over target -> releases W and coasts (0.0), never touches S brake
    st_over = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=72.0 / 3.6, speed_kmh=72.0, forward_speed_mps=72.0 / 3.6,
    )
    cmd_over = ctrl.compute(st_over, tracker.update(st_over, cfg), dt_s=1 / 30.0)
    assert cmd_over.u_throttle == 0.0


def test_stuck_detector_triggers_reverse_recovery() -> None:
    det = StuckDetector(stuck_speed_kmh=2.0, stuck_timeout_s=1.0, stuck_reverse_s=0.5)
    # 0.8s stuck -> not yet
    for _ in range(8):
        assert det.update(speed_kmh=0.5, commanding_throttle=True, dt_s=0.1) is False
    # Cross 1.0s -> reverse triggers
    for _ in range(3):
        active = det.update(speed_kmh=0.5, commanding_throttle=True, dt_s=0.1)
    assert active is True
    # After reverse window completes -> clears
    for _ in range(6):
        active = det.update(speed_kmh=0.5, commanding_throttle=True, dt_s=0.1)
    assert active is False


def test_route_tracker_handles_steep_hill_without_stalling() -> None:
    cfg = AutopilotConfig()
    # Road climbs 12m over 80m; car slightly lags in Z by 2.5m (within 4m deadband)
    poly = [(0.0, 0.0, 10.0), (40.0, 0.0, 16.0), (80.0, 0.0, 22.0)]
    tracker = RouteTracker(poly)
    st = VehicleState(
        in_vehicle=True, x=55.0, y=0.0, z=15.5,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=10.0, speed_kmh=36.0, forward_speed_mps=10.0,
    )
    track = tracker.update(st, cfg)
    assert track.progress_m == pytest.approx(55.0, abs=1.0)
    assert track.road_z == pytest.approx(18.25, abs=0.2)


def test_detect_lead_vehicle_and_acc_braking() -> None:
    cfg = AutopilotConfig(
        cruise_speed_kmh=105.0,
        follow_min_gap_m=9.0,
        follow_emergency_gap_m=7.5,
        speed_hysteresis_high_kmh=8.0,
        throttle_switch_cooldown_s=0.0,
        dodge_enabled=False,
    )
    poly = [(0.0, 0.0, 10.0), (100.0, 0.0, 10.0), (200.0, 0.0, 10.0)]
    tracker = RouteTracker(poly)
    ctrl = CenterlineController(cfg)

    st = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=20.0, speed_kmh=72.0, forward_speed_mps=20.0,
    )
    track = tracker.update(st, cfg)

    # Oncoming car in adjacent lane (y=+5.2m) and car behind (x=2.0) must be ignored
    npcs_clear = [
        NpcVehicle(x=35.0, y=5.2, z=10.0, fx=-1.0, fy=0.0, speed_mps=12.0, speed_kmh=43.2),
        NpcVehicle(x=2.0, y=0.0, z=10.0, fx=1.0, fy=0.0, speed_mps=15.0, speed_kmh=54.0),
    ]
    lead_none = detect_lead_vehicle(st, npcs_clear, tracker)
    assert lead_none.detected is False

    # Open road & far below 105 km/h -> full throttle (u_throttle == 1.0)
    cmd_free = ctrl.compute(st, track, dt_s=1 / 30.0, lead=lead_none)
    assert cmd_free.u_throttle == pytest.approx(1.0)

    # Slow lead car 20m ahead -> dist = 20 - 4.5 = 15.5m -> target speed capped well below 105 km/h
    npcs_ahead = [
        NpcVehicle(x=30.0, y=0.5, z=10.0, fx=1.0, fy=0.0, speed_mps=10.0, speed_kmh=36.0),
    ]
    lead_ahead = detect_lead_vehicle(st, npcs_ahead, tracker)
    assert lead_ahead.detected is True
    assert lead_ahead.distance_m == pytest.approx(15.5)
    cmd_follow = ctrl.compute(st, track, dt_s=1 / 30.0, lead=lead_ahead)
    assert cmd_follow.target_kmh < 50.0
    assert cmd_follow.u_throttle < 0.0

    # Emergency gap <= 7.5m -> hard brake (-1.0)
    npcs_close = [
        NpcVehicle(x=21.0, y=0.0, z=10.0, fx=1.0, fy=0.0, speed_mps=2.0, speed_kmh=7.2),
    ]
    lead_close = detect_lead_vehicle(st, npcs_close, tracker)
    assert lead_close.detected is True
    assert lead_close.distance_m == pytest.approx(6.5)
    cmd_emg = ctrl.compute(st, track, dt_s=1 / 30.0, lead=lead_close)
    assert cmd_emg.u_throttle == pytest.approx(-1.0)


def test_dodge_first_passes_when_lane_clear() -> None:
    cfg = AutopilotConfig(
        dodge_enabled=True,
        dodge_trigger_dist_m=24.0,
        dodge_lateral_offset_m=2.8,
        twoway_overtake_enabled=True,
        twoway_overtake_max_lead_kmh=42.0,
        twoway_overtake_offset_m=3.5,
    )
    poly = [(0.0, 0.0, 10.0), (120.0, 0.0, 10.0)]

    st = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=20.0, speed_kmh=72.0, forward_speed_mps=20.0,
    )
    npcs_slow = [NpcVehicle(x=28.0, y=-0.3, z=10.0, fx=1.0, fy=0.0, speed_mps=7.0, speed_kmh=25.2)]

    # Multi-lane road (fwd_lanes=2) + left clear -> passes left without braking
    tracker_multi = RouteTracker(poly, seg_fwd_lanes=[2])
    track_multi = tracker_multi.update(st, cfg)
    lead_multi = detect_lead_vehicle(st, npcs_slow, tracker_multi)
    assert lead_multi.detected is True and lead_multi.left_clear is True
    cmd = CenterlineController(cfg).compute(st, track_multi, dt_s=0.1, lead=lead_multi)
    assert cmd.dodge_offset_m > 0.5
    assert cmd.u_steer > 0.1
    assert cmd.u_throttle >= 0.0

    # Straight 2-way road (fwd_lanes=1) with slow car and clear oncoming -> overtakes left safely
    tracker_twoway = RouteTracker(poly, seg_fwd_lanes=[1])
    track_twoway = tracker_twoway.update(st, cfg)
    lead_twoway_clear = detect_lead_vehicle(st, npcs_slow, tracker_twoway)
    assert lead_twoway_clear.oncoming_clear is True
    cmd_ow = CenterlineController(cfg).compute(st, track_twoway, dt_s=0.1, lead=lead_twoway_clear)
    assert cmd_ow.dodge_offset_m > 0.5
    assert cmd_ow.u_steer > 0.1

    # Straight 2-way road with oncoming car in left lane -> aborts overtake and slows/coasts in lane
    npcs_oncoming = npcs_slow + [
        NpcVehicle(x=50.0, y=3.5, z=10.0, fx=-1.0, fy=0.0, speed_mps=15.0, speed_kmh=54.0)
    ]
    lead_blocked = detect_lead_vehicle(st, npcs_oncoming, tracker_twoway)
    assert lead_blocked.oncoming_clear is False
    cmd_abort = CenterlineController(cfg).compute(st, track_twoway, dt_s=0.1, lead=lead_blocked)
    assert cmd_abort.dodge_offset_m == pytest.approx(0.0)
    assert cmd_abort.u_throttle <= 0.0


def test_braking_never_reverses_when_stopped_and_traffic_does_not_trigger_stuck() -> None:
    cfg = AutopilotConfig(stuck_timeout_s=2.0, follow_emergency_gap_m=6.0)
    poly = [(0.0, 0.0, 10.0), (100.0, 0.0, 10.0)]
    tracker = RouteTracker(poly)
    ctrl = CenterlineController(cfg)

    # Nearly stopped behind a stopped NPC car at 6.0m emergency gap -> u_throttle must be 0.0 (no S reverse!)
    st_stopped = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=0.2, speed_kmh=0.7, forward_speed_mps=0.2,
    )
    track = tracker.update(st_stopped, cfg)
    lead_stopped = LeadVehicleInfo(detected=True, distance_m=5.5, speed_kmh=0.0)
    for _ in range(40):  # 4.0s waiting in traffic > 2.0s stuck_timeout_s
        cmd = ctrl.compute(st_stopped, track, dt_s=0.1, lead=lead_stopped)
        assert cmd.u_throttle == pytest.approx(0.0)
        assert cmd.reversing is False


def test_handbrake_drift_tap_on_sharp_car_corner_and_disabled_on_bike() -> None:
    cfg = AutopilotConfig(
        handbrake_drift_enabled=True,
        handbrake_min_speed_kmh=46.0,
        handbrake_alpha_rad=0.45,
        handbrake_max_yaw_rate=1.15,
        handbrake_pulse_s=0.35,
    )
    poly = [(0.0, 0.0, 10.0), (20.0, 0.0, 10.0), (20.0, 30.0, 10.0)]
    tracker = RouteTracker(poly)
    ctrl = CenterlineController(cfg)

    # Car approaching sharp 90-deg left corner at 60 km/h
    st_car = VehicleState(
        in_vehicle=True, x=15.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=16.7, speed_kmh=60.0, forward_speed_mps=16.7,
        yaw_rate=0.2, vehicle_subclass=0,
    )
    track = tracker.update(st_car, cfg)
    assert abs(track.alpha_rad) >= cfg.handbrake_alpha_rad
    cmd = ctrl.compute(st_car, track, dt_s=0.05)
    assert cmd.handbrake is True

    # Once yaw_rate exceeds handbrake_max_yaw_rate, release SPACE immediately
    st_spinning = VehicleState(
        in_vehicle=True, x=15.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=16.7, speed_kmh=60.0, forward_speed_mps=16.7,
        yaw_rate=1.30, vehicle_subclass=0,
    )
    cmd_cut = ctrl.compute(st_spinning, track, dt_s=0.05)
    assert cmd_cut.handbrake is False

    # Bikes never trigger handbrake drift tap
    ctrl_bike = CenterlineController(cfg)
    st_bike = VehicleState(
        in_vehicle=True, x=15.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=16.7, speed_kmh=60.0, forward_speed_mps=16.7,
        yaw_rate=0.2, vehicle_subclass=9,
    )
    cmd_bike = ctrl_bike.compute(st_bike, track, dt_s=0.05)
    assert cmd_bike.handbrake is False


def test_intersection_cross_traffic_yield() -> None:
    poly = [(0.0, 0.0, 10.0), (50.0, 0.0, 10.0)]
    tracker = RouteTracker(poly)
    st = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=10.0, speed_kmh=36.0, forward_speed_mps=10.0,
    )
    # NPC on our right (y=-6 -> lat=+6) driving left (+Y, fx=0, fy=1) toward intersection 12m ahead
    npc_closing = [NpcVehicle(x=22.0, y=-6.0, z=10.0, fx=0.0, fy=1.0, speed_mps=6.0, speed_kmh=21.6)]
    lead_yield = detect_lead_vehicle(st, npc_closing, tracker, approaching_intersection=True)
    assert lead_yield.detected is True
    assert lead_yield.speed_kmh == pytest.approx(0.0)

    # Same NPC driving away (-Y, fx=0, fy=-1) must be ignored
    npc_departing = [NpcVehicle(x=22.0, y=-6.0, z=10.0, fx=0.0, fy=-1.0, speed_mps=6.0, speed_kmh=21.6)]
    lead_clear = detect_lead_vehicle(st, npc_departing, tracker, approaching_intersection=True)
    assert lead_clear.detected is False


def test_highway_segment_raises_cruise_speed_and_schmitt_latch() -> None:
    cfg = AutopilotConfig(
        cruise_speed_kmh=88.0,
        highway_cruise_speed_kmh=110.0,
        speed_hysteresis_low_kmh=6.0,
        speed_hysteresis_high_kmh=16.0,
    )
    poly = [(0.0, 0.0, 10.0), (200.0, 0.0, 10.0)]
    tracker_hwy = RouteTracker(poly, seg_is_highway=[True])
    ctrl = CenterlineController(cfg)

    # Below 110 - 6 = 104 -> latches W = 1.0
    st1 = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=95.0 / 3.6, speed_kmh=95.0, forward_speed_mps=95.0 / 3.6,
    )
    cmd1 = ctrl.compute(st1, tracker_hwy.update(st1, cfg), dt_s=0.033)
    assert cmd1.target_kmh == pytest.approx(110.0)
    assert cmd1.u_throttle == pytest.approx(1.0)

    # Inside [104, 110] while latched -> stays 1.0 (no W micro-flicker!)
    st2 = VehicleState(
        in_vehicle=True, x=15.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=108.0 / 3.6, speed_kmh=108.0, forward_speed_mps=108.0 / 3.6,
    )
    cmd2 = ctrl.compute(st2, tracker_hwy.update(st2, cfg), dt_s=0.033)
    assert cmd2.u_throttle == pytest.approx(1.0)

    # Exceeds target + 1.5 -> unlatches and coasts at 0.0
    st3 = VehicleState(
        in_vehicle=True, x=20.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=112.0 / 3.6, speed_kmh=112.0, forward_speed_mps=112.0 / 3.6,
    )
    cmd3 = ctrl.compute(st3, tracker_hwy.update(st3, cfg), dt_s=0.033)
    assert cmd3.u_throttle == pytest.approx(0.0)

    # Drops to 107 (> 110 - 6) while unlatched -> keeps coasting 0.0 until < 104
    st4 = VehicleState(
        in_vehicle=True, x=25.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=107.0 / 3.6, speed_kmh=107.0, forward_speed_mps=107.0 / 3.6,
    )
    cmd4 = ctrl.compute(st4, tracker_hwy.update(st4, cfg), dt_s=0.033)
    assert cmd4.u_throttle == pytest.approx(0.0)


def test_throttle_switch_lockout_prevents_ws_spam() -> None:
    cfg = AutopilotConfig(
        cruise_speed_kmh=60.0,
        speed_hysteresis_low_kmh=5.0,
        speed_hysteresis_high_kmh=10.0,
        throttle_switch_cooldown_s=0.40,
    )
    poly = [(0.0, 0.0, 10.0), (200.0, 0.0, 10.0)]
    tracker = RouteTracker(poly)
    ctrl = CenterlineController(cfg)

    # First tick accelerating (W)
    st_fast_accel = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=40.0 / 3.6, speed_kmh=40.0, forward_speed_mps=40.0 / 3.6,
    )
    cmd_w = ctrl.compute(st_fast_accel, tracker.update(st_fast_accel, cfg), dt_s=0.033)
    assert cmd_w.u_throttle == pytest.approx(1.0)

    # Immediately jumps over brake ceiling -> MUST coast (0.0) for cooldown instead of flipping W->S instantly
    st_over = VehicleState(
        in_vehicle=True, x=20.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=80.0 / 3.6, speed_kmh=80.0, forward_speed_mps=80.0 / 3.6,
    )
    cmd_lock = ctrl.compute(st_over, tracker.update(st_over, cfg), dt_s=0.10)
    assert cmd_lock.u_throttle == pytest.approx(0.0)

    # Emergency < 6m bypasses lockout and brakes immediately
    lead_emg = LeadVehicleInfo(detected=True, distance_m=5.0, speed_kmh=0.0)
    cmd_emg = ctrl.compute(st_over, tracker.update(st_over, cfg), dt_s=0.033, lead=lead_emg)
    assert cmd_emg.u_throttle == pytest.approx(-1.0)


def test_ttc_early_overtake_triggers_at_high_speed_without_braking() -> None:
    cfg = AutopilotConfig(cruise_speed_kmh=160.0, highway_cruise_speed_kmh=175.0)
    poly = [(0.0, 0.0, 10.0), (200.0, 0.0, 10.0)]
    tracker = RouteTracker(poly, seg_fwd_lanes=[2])
    ctrl = CenterlineController(cfg)

    st = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=40.0, speed_kmh=144.0, forward_speed_mps=40.0,
    )
    # Lead car 42.5m ahead (distance_m = 38.0m > fixed 26m) at 36 km/h -> TTC ~ 1.27s triggers early overtake
    npcs = [NpcVehicle(x=52.5, y=0.0, z=10.0, fx=1.0, fy=0.0, speed_mps=10.0, speed_kmh=36.0)]
    track = tracker.update(st, cfg)
    lead = detect_lead_vehicle(st, npcs, tracker, s_car=track.progress_m)
    assert lead.detected is True
    assert lead.distance_m == pytest.approx(38.0)

    for _ in range(2):
        cmd = ctrl.compute(st, track, dt_s=0.1, lead=lead)
    assert cmd.dodge_offset_m > 0.5
    assert cmd.u_steer > 0.1
    assert cmd.u_throttle > 0.5


def test_bidirectional_overtake_passes_right_from_left_lane_without_braking() -> None:
    cfg = AutopilotConfig()
    poly = [(0.0, 0.0, 10.0), (200.0, 0.0, 10.0)]
    tracker = RouteTracker(poly, seg_fwd_lanes=[2])
    ctrl = CenterlineController(cfg)

    # Already in left lane (y=+3.2), slow car directly ahead in left lane at (x+22, y=+3.2), right lane clear
    st = VehicleState(
        in_vehicle=True, x=10.0, y=3.2, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=60.0 / 3.6, speed_kmh=60.0, forward_speed_mps=60.0 / 3.6,
    )
    npcs = [NpcVehicle(x=32.0, y=3.2, z=10.0, fx=1.0, fy=0.0, speed_mps=8.0, speed_kmh=28.8)]
    track = tracker.update(st, cfg)
    lead = detect_lead_vehicle(st, npcs, tracker)
    assert lead.detected is True and lead.right_clear is True

    cmd = ctrl.compute(st, track, dt_s=0.1, lead=lead)
    assert cmd.u_steer < -0.1
    assert cmd.u_throttle > 0.5


def test_overtake_holds_lane_while_passed_car_is_abeam() -> None:
    cfg = AutopilotConfig()
    poly = [(0.0, 0.0, 10.0), (200.0, 0.0, 10.0)]
    tracker = RouteTracker(poly, seg_fwd_lanes=[2])
    ctrl = CenterlineController(cfg)

    st_init = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=72.0 / 3.6, speed_kmh=72.0, forward_speed_mps=72.0 / 3.6,
    )
    npcs_ahead = [NpcVehicle(x=30.0, y=0.0, z=10.0, fx=1.0, fy=0.0, speed_mps=7.0, speed_kmh=25.2)]
    lead_init = detect_lead_vehicle(st_init, npcs_ahead, tracker)
    for _ in range(3):
        cmd_init = ctrl.compute(st_init, tracker.update(st_init, cfg), dt_s=0.1, lead=lead_init)
    held_offset = cmd_init.dodge_offset_m
    assert held_offset > 1.5

    # Now alongside the passed car (car is 3m to our right, no car ahead); expire hold timer across >1.2s
    st_pass = VehicleState(
        in_vehicle=True, x=40.0, y=3.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=72.0 / 3.6, speed_kmh=72.0, forward_speed_mps=72.0 / 3.6,
    )
    npcs_abeam = [NpcVehicle(x=40.0, y=0.0, z=10.0, fx=1.0, fy=0.0, speed_mps=7.0, speed_kmh=25.2)]
    track_pass = tracker.update(st_pass, cfg)
    lead_abeam = detect_lead_vehicle(st_pass, npcs_abeam, tracker, s_car=track_pass.progress_m)
    assert lead_abeam.detected is False and lead_abeam.right_abeam is True

    for _ in range(20):
        cmd_hold = ctrl.compute(st_pass, track_pass, dt_s=0.1, lead=lead_abeam)
    assert cmd_hold.dodge_offset_m == pytest.approx(held_offset)


def test_throttle_switch_lockout_never_deadlocks_and_no_stationary_steer_spam() -> None:
    cfg = AutopilotConfig(
        cruise_speed_kmh=175.0,
        throttle_switch_cooldown_s=0.40,
        speed_hysteresis_high_kmh=10.0,
    )
    poly = [(0.0, 0.0, 10.0), (200.0, 0.0, 10.0)]
    tracker = RouteTracker(poly)
    ctrl = CenterlineController(cfg)

    # 1) Brake first so _last_throttle_sign becomes -1
    st_brake = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=200.0 / 3.6, speed_kmh=200.0, forward_speed_mps=200.0 / 3.6,
    )
    cmd_b = ctrl.compute(st_brake, tracker.update(st_brake, cfg), dt_s=0.1)
    assert cmd_b.u_throttle < 0.0

    # 2) At 60 km/h wanting W: first tick coasts due to cooldown, then after >0.40s switches cleanly to W=1.0 (no deadlock!)
    st_cruise = VehicleState(
        in_vehicle=True, x=20.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=60.0 / 3.6, speed_kmh=60.0, forward_speed_mps=60.0 / 3.6,
    )
    track_cruise = tracker.update(st_cruise, cfg)
    cmd_coast = ctrl.compute(st_cruise, track_cruise, dt_s=0.1)
    assert cmd_coast.u_throttle == pytest.approx(0.0)
    for _ in range(5):
        cmd_go = ctrl.compute(st_cruise, track_cruise, dt_s=0.1)
    assert cmd_go.u_throttle == pytest.approx(1.0)

    # 3) Brake again, then launch from stop (0.5 km/h) -> immediate W=1.0 on the very first tick
    ctrl.compute(st_brake, tracker.update(st_brake, cfg), dt_s=0.1)
    st_stop_clear = VehicleState(
        in_vehicle=True, x=30.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=0.5 / 3.6, speed_kmh=0.5, forward_speed_mps=0.5 / 3.6,
    )
    cmd_launch = ctrl.compute(st_stop_clear, tracker.update(st_stop_clear, cfg), dt_s=0.033)
    assert cmd_launch.u_throttle == pytest.approx(1.0)

    # 4) Stationary behind stopped car off-center -> zero throttle and zero steering (no A/D spam!)
    st_parked = VehicleState(
        in_vehicle=True, x=30.0, y=2.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=0.2 / 3.6, speed_kmh=0.2, forward_speed_mps=0.2 / 3.6,
    )
    lead_parked = LeadVehicleInfo(detected=True, distance_m=5.0, speed_kmh=0.0)
    cmd_parked = ctrl.compute(st_parked, tracker.update(st_parked, cfg), dt_s=0.033, lead=lead_parked)
    assert cmd_parked.u_throttle == pytest.approx(0.0)
    assert cmd_parked.u_steer == pytest.approx(0.0)


def test_corner_liftoff_and_handbrake_release_gas_to_prevent_understeer() -> None:
    # 1) Sharp corner at 75 km/h with default config (handbrake_drift_enabled=True) -> handbrake=True & W released
    cfg = AutopilotConfig()
    poly_sharp = [(0.0, 0.0, 10.0), (20.0, 0.0, 10.0), (20.0, 35.0, 10.0)]
    tracker_sharp = RouteTracker(poly_sharp)
    ctrl_sharp = CenterlineController(cfg)

    st_sharp = VehicleState(
        in_vehicle=True, x=15.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=75.0 / 3.6, speed_kmh=75.0, forward_speed_mps=75.0 / 3.6,
        yaw_rate=0.1, vehicle_subclass=0,
    )
    track_sharp = tracker_sharp.update(st_sharp, cfg)
    assert abs(track_sharp.alpha_rad) >= cfg.handbrake_alpha_rad
    cmd_hb = ctrl_sharp.compute(st_sharp, track_sharp, dt_s=0.05)
    assert cmd_hb.handbrake is True
    assert cmd_hb.u_throttle <= 0.0

    # 2) Mid-turn lift-off with handbrake_drift_enabled=False -> caps speed and releases W instead of plowing
    cfg_lift = AutopilotConfig(handbrake_drift_enabled=False, cruise_speed_kmh=128.0)
    poly_mid = [(0.0, 0.0, 10.0), (40.0, 0.0, 10.0), (65.0, 22.0, 10.0)]
    tracker_mid = RouteTracker(poly_mid)
    ctrl_mid = CenterlineController(cfg_lift)

    st_mid = VehicleState(
        in_vehicle=True, x=35.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=70.0 / 3.6, speed_kmh=70.0, forward_speed_mps=70.0 / 3.6,
        yaw_rate=0.1, vehicle_subclass=0,
    )
    track_mid = tracker_mid.update(st_mid, cfg_lift)
    assert abs(track_mid.alpha_rad) >= 0.30
    cmd_lift = ctrl_mid.compute(st_mid, track_mid, dt_s=0.05)
    assert cmd_lift.target_kmh < 90.0
    assert cmd_lift.u_throttle <= 0.0


def test_stale_overtake_hold_does_not_blind_acc_for_new_blocking_car() -> None:
    cfg = AutopilotConfig()
    poly = [(0.0, 0.0, 10.0), (200.0, 0.0, 10.0)]
    tracker = RouteTracker(poly, seg_fwd_lanes=[2])
    ctrl = CenterlineController(cfg)

    # Start an overtake so _overtake_hold_s > 0 and _dodge_offset > 1.5
    st1 = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=25.0, speed_kmh=90.0, forward_speed_mps=25.0,
    )
    lead1 = LeadVehicleInfo(detected=True, distance_m=22.0, speed_kmh=30.0, lateral_m=0.0, left_clear=True, right_clear=False)
    for _ in range(3):
        cmd1 = ctrl.compute(st1, tracker.update(st1, cfg), dt_s=0.1, lead=lead1)
    assert cmd1.dodge_offset_m > 1.5

    # Immediately encounter a new slow blocking car at 16m with BOTH adjacent lanes blocked -> ACC must brake/slow!
    st2 = VehicleState(
        in_vehicle=True, x=40.0, y=2.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=25.0, speed_kmh=90.0, forward_speed_mps=25.0,
    )
    lead_blocked = LeadVehicleInfo(
        detected=True, distance_m=16.0, speed_kmh=15.0, lateral_m=0.0, left_clear=False, right_clear=False,
    )
    cmd2 = ctrl.compute(st2, tracker.update(st2, cfg), dt_s=0.05, lead=lead_blocked)
    assert cmd2.target_kmh < 50.0
    assert cmd2.u_throttle <= 0.0


def test_short_lane_jog_does_not_cause_false_curvature_braking() -> None:
    cfg = AutopilotConfig()
    # Straight road with a short 3m / 0.5m lane-width transition jog
    poly = [(0.0, 0.0, 10.0), (30.0, 0.0, 10.0), (33.0, 0.5, 10.0), (90.0, 0.5, 10.0)]
    tracker = RouteTracker(poly)
    ctrl = CenterlineController(cfg)

    st = VehicleState(
        in_vehicle=True, x=10.0, y=0.0, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=100.0 / 3.6, speed_kmh=100.0, forward_speed_mps=100.0 / 3.6,
    )
    track = tracker.update(st, cfg)
    assert track.curvature < 0.01
    cmd = ctrl.compute(st, track, dt_s=0.05)
    assert cmd.target_kmh > 95.0
    assert cmd.u_throttle >= 0.0


def test_police_evasion_gated_by_wanted_level_and_boxed_in_reverse() -> None:
    cfg = AutopilotConfig()
    poly = [(0.0, 0.0, 10.0), (200.0, 0.0, 10.0)]
    tracker = RouteTracker(poly, seg_fwd_lanes=[2])
    ctrl = CenterlineController(cfg)

    st = VehicleState(
        in_vehicle=True,
        x=10.0,
        y=0.0,
        z=10.0,
        fx=1.0,
        fy=0.0,
        heading=0.0,
        speed_mps=15.0,
        speed_kmh=54.0,
        forward_speed_mps=15.0,
    )
    # Stopped sideways LSPD car 12m ahead on right edge (+lat)
    cop_car = NpcVehicle(
        x=22.0,
        y=-0.5,
        z=10.0,
        fx=0.0,
        fy=1.0,
        speed_mps=0.0,
        speed_kmh=0.0,
        model_id=596,
    )

    # 1. Wanted == 0 -> normal traffic handling (police_threat False)
    lead_0 = detect_lead_vehicle(st, [cop_car], tracker, s_car=10.0, wanted_level=0)
    assert lead_0.police_threat is False

    # 2. Wanted == 2 + clear left lane -> swerve left (+1) without polite braking
    lead_2 = detect_lead_vehicle(st, [cop_car], tracker, s_car=10.0, wanted_level=2)
    assert lead_2.police_threat is True
    assert lead_2.police_evade_dir == 1
    cmd_evade = ctrl.compute(st, tracker.update(st, cfg), dt_s=0.05, lead=lead_2)
    assert cmd_evade.reversing is False
    assert cmd_evade.dodge_offset_m > 0.0
    assert cmd_evade.u_throttle >= 0.0

    # 3. Boxed in (< 6m ahead, slow speed, both sides blocked) -> immediate reverse escape
    st_slow = VehicleState(
        in_vehicle=True,
        x=10.0,
        y=0.0,
        z=10.0,
        fx=1.0,
        fy=0.0,
        heading=0.0,
        speed_mps=2.0,
        speed_kmh=7.2,
        forward_speed_mps=2.0,
    )
    cop_front = NpcVehicle(x=15.0, y=0.0, z=10.0, fx=0.0, fy=1.0, speed_mps=0.0, speed_kmh=0.0, model_id=596)
    cop_left = NpcVehicle(x=13.0, y=3.0, z=10.0, fx=1.0, fy=0.0, speed_mps=0.0, speed_kmh=0.0, model_id=596)
    cop_right = NpcVehicle(x=13.0, y=-3.0, z=10.0, fx=1.0, fy=0.0, speed_mps=0.0, speed_kmh=0.0, model_id=596)
    lead_box = detect_lead_vehicle(st_slow, [cop_front, cop_left, cop_right], tracker, s_car=10.0, wanted_level=3)
    assert lead_box.police_threat is True
    assert lead_box.police_boxed_in is True
    cmd_rev = ctrl.compute(st_slow, tracker.update(st_slow, cfg), dt_s=0.05, lead=lead_box)
    assert cmd_rev.reversing is True
    assert cmd_rev.u_throttle < 0.0


def test_bike_max_speed_and_no_corner_liftoff() -> None:
    bike_cfg = _profile_cfg(AutopilotConfig(), is_bike=True)
    ctrl = CenterlineController(bike_cfg)
    st_bike = VehicleState(
        in_vehicle=True,
        x=10.0,
        y=0.0,
        z=10.0,
        fx=1.0,
        fy=0.0,
        heading=0.0,
        speed_mps=90.0 / 3.6,
        speed_kmh=90.0,
        forward_speed_mps=90.0 / 3.6,
        vehicle_subclass=9,
    )
    track_curve = TrackMetrics(
        cte_m=0.0,
        alpha_rad=0.35,
        curvature=0.015,
        remaining_m=500.0,
        off_route=False,
        arrived=False,
        lookahead_x=25.0,
        lookahead_y=8.0,
        progress_m=10.0,
        lookahead_dist_m=15.0,
    )
    cmd = ctrl.compute(st_bike, track_curve, dt_s=0.033)
    assert cmd.target_kmh >= 120.0
    assert cmd.u_throttle == pytest.approx(1.0)


def test_bike_lean_forward_tuck_pulse() -> None:
    bike_cfg = _profile_cfg(AutopilotConfig(), is_bike=True)
    pwm = KeyboardPulseModulator(bike_cfg)
    keys = pwm.step(0.0, 1.0, 0.0, lean_forward=True)
    assert keys.key_w is True
    assert keys.key_up is True
    assert keys.key_down is False


def test_bike_90deg_corner_slows_and_deadlock_escapes() -> None:
    bike_cfg = _profile_cfg(AutopilotConfig(), is_bike=True)
    ctrl = CenterlineController(bike_cfg)
    st_fast = VehicleState(
        in_vehicle=True,
        x=10.0,
        y=0.0,
        z=10.0,
        fx=1.0,
        fy=0.0,
        heading=0.0,
        speed_mps=100.0 / 3.6,
        speed_kmh=100.0,
        forward_speed_mps=100.0 / 3.6,
        vehicle_subclass=9,
    )
    track_90 = TrackMetrics(
        cte_m=0.0,
        alpha_rad=0.10,
        curvature=0.08,
        remaining_m=500.0,
        off_route=False,
        arrived=False,
        lookahead_x=25.0,
        lookahead_y=0.0,
        progress_m=10.0,
        lookahead_dist_m=15.0,
    )
    cmd_corner = ctrl.compute(st_fast, track_90, dt_s=0.033)
    assert cmd_corner.target_kmh <= 65.0

    # Bike stopped behind stopped car with left clear -> escapes instead of deadlocking at 0
    ctrl_escape = CenterlineController(bike_cfg)
    st_stop = VehicleState(
        in_vehicle=True,
        x=10.0,
        y=0.0,
        z=10.0,
        fx=1.0,
        fy=0.0,
        heading=0.0,
        speed_mps=0.0,
        speed_kmh=0.0,
        forward_speed_mps=0.0,
        vehicle_subclass=9,
    )
    track_str = TrackMetrics(
        cte_m=0.0,
        alpha_rad=0.0,
        curvature=0.0,
        remaining_m=500.0,
        off_route=False,
        arrived=False,
        lookahead_x=30.0,
        lookahead_y=0.0,
        progress_m=10.0,
        lookahead_dist_m=15.0,
    )
    lead_open_left = LeadVehicleInfo(
        detected=True,
        distance_m=2.5,
        speed_kmh=0.0,
        lateral_m=0.0,
        left_clear=True,
        right_clear=False,
    )
    cmd_esc = None
    for _ in range(15):  # 1.5s >= 1.2s
        cmd_esc = ctrl_escape.compute(st_stop, track_str, dt_s=0.1, lead=lead_open_left)
    assert cmd_esc is not None
    assert cmd_esc.u_throttle > 0.5
    assert cmd_esc.dodge_offset_m > 1.5

    # Bike stopped and completely boxed in -> triggers reverse escape after >= 2.2s + stuck_timeout_s
    ctrl_boxed = CenterlineController(bike_cfg)
    lead_boxed = LeadVehicleInfo(
        detected=True,
        distance_m=2.5,
        speed_kmh=0.0,
        lateral_m=0.0,
        left_clear=False,
        right_clear=False,
    )
    rev_triggered = False
    for _ in range(50):  # 5.0s > 2.2s + 2.0s stuck_timeout_s
        c = ctrl_boxed.compute(st_stop, track_str, dt_s=0.1, lead=lead_boxed)
        if c.reversing:
            rev_triggered = True
            break
    assert rev_triggered is True









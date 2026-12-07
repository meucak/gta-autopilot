"""Tests for RouteTracker, CenterlineController, and StuckDetector."""

from __future__ import annotations

import math

import pytest

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.controller import CenterlineController, RouteTracker, StuckDetector
from gta_autopilot.memory import VehicleState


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
    cfg = AutopilotConfig(cruise_speed_kmh=70.0, min_corner_speed_kmh=22.0, max_lat_accel_mps2=6.0)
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


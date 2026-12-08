"""Tests for F9 Drift Mode slip-angle math, state machine, and 3-DOF RWD simulator."""

from __future__ import annotations

import math

import pytest

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.controller import LeadVehicleInfo, RouteTracker
from gta_autopilot.drift import (
    PHASE_ARMED,
    PHASE_INITIATE,
    PHASE_SUSTAIN,
    DriftController,
    load_handling_db,
    signed_upcoming_curvature,
)
from gta_autopilot.drift_sim import run_drift_sim
from gta_autopilot.memory import VehicleState
from gta_autopilot.road_graph import RoadGraph


def test_vehicle_state_slip_angle_signs() -> None:
    # Facing North (+Y): fx=0, fy=1. Left normal is (-1, 0).
    # Left drift: car nose points North while moving slightly right (+X, +Y) -> v_left < 0 -> slip < 0.
    st_left = VehicleState(
        in_vehicle=True,
        fx=0.0,
        fy=1.0,
        heading=math.pi / 2.0,
        forward_speed_mps=16.0,
        vx_mps=6.0,
        vy_mps=16.0,
    )
    assert st_left.lateral_speed_mps == pytest.approx(-6.0)
    assert st_left.slip_angle_rad < -0.30

    # Right drift: moving slightly left (-X, +Y) -> v_left > 0 -> slip > 0.
    st_right = VehicleState(
        in_vehicle=True,
        fx=0.0,
        fy=1.0,
        heading=math.pi / 2.0,
        forward_speed_mps=16.0,
        vx_mps=-6.0,
        vy_mps=16.0,
    )
    assert st_right.lateral_speed_mps == pytest.approx(6.0)
    assert st_right.slip_angle_rad > 0.30


def test_drift_controller_initiates_countersteers_and_aborts_safely() -> None:
    cfg = AutopilotConfig()
    # 90-degree left turn polyline
    poly = [
        (0.0, 0.0, 10.0),
        (0.0, 40.0, 10.0),
        (0.0, 70.0, 10.0),
        (-20.0, 95.0, 10.0),
        (-55.0, 105.0, 10.0),
        (-110.0, 105.0, 10.0),
    ]
    tracker = RouteTracker(poly)
    assert signed_upcoming_curvature(tracker, s_car=50.0, lookahead_m=32.0) > 0.01

    ctrl = DriftController(cfg)
    assert ctrl.phase == PHASE_ARMED

    # Approaching corner at 65 km/h
    st_approach = VehicleState(
        in_vehicle=True,
        x=0.0,
        y=62.0,
        z=10.0,
        fx=0.0,
        fy=1.0,
        heading=math.pi / 2.0,
        speed_mps=18.0,
        speed_kmh=64.8,
        forward_speed_mps=18.0,
        vx_mps=0.0,
        vy_mps=18.0,
        yaw_rate=0.0,
    )
    track = tracker.update(st_approach, cfg)
    cmd1, telem1 = ctrl.compute(st_approach, track, tracker, dt_s=1.0 / 30.0)
    assert telem1.phase == PHASE_INITIATE
    assert telem1.turn_dir == 1
    assert cmd1.handbrake is True
    assert cmd1.u_steer > 0.5  # Turn-in left

    # Rear breaks loose into a big left drift (-28 deg slip) -> transitions to SUSTAIN
    st_slide = VehicleState(
        in_vehicle=True,
        x=-3.0,
        y=75.0,
        z=10.0,
        fx=-0.45,
        fy=0.893,
        heading=math.atan2(0.893, -0.45),
        speed_mps=17.0,
        speed_kmh=61.2,
        forward_speed_mps=15.0,
        vx_mps=-1.2,
        vy_mps=16.8,
        yaw_rate=1.30,
    )
    track2 = tracker.update(st_slide, cfg)
    _cmd2, telem2 = ctrl.compute(st_slide, track2, tracker, dt_s=1.0 / 30.0)
    assert telem2.phase == PHASE_SUSTAIN

    # Over-angle (-44 deg slip, beyond spinout threshold) -> full right countersteer (-1) & zero gas
    st_over = VehicleState(
        in_vehicle=True,
        x=-6.0,
        y=82.0,
        z=10.0,
        fx=-0.85,
        fy=0.527,
        heading=math.atan2(0.527, -0.85),
        speed_mps=16.0,
        speed_kmh=57.6,
        forward_speed_mps=11.0,
        vx_mps=-3.0,
        vy_mps=15.7,
        yaw_rate=2.45,
    )
    track3 = tracker.update(st_over, cfg)
    cmd3, telem3 = ctrl.compute(st_over, track3, tracker, dt_s=1.0 / 30.0)
    assert cmd3.u_steer == pytest.approx(-1.0)
    assert cmd3.u_throttle == pytest.approx(0.0)
    assert telem3.active_countersteer is True

    # Traffic emergency aborts drift immediately
    lead = LeadVehicleInfo(detected=True, distance_m=8.0, speed_kmh=10.0)
    cmd4, telem4 = ctrl.compute(st_slide, track2, tracker, dt_s=1.0 / 30.0, lead=lead)
    assert telem4.phase == PHASE_ARMED
    assert cmd4.u_throttle <= 0.0

    # Bike never drifts
    st_bike = VehicleState(
        in_vehicle=True,
        x=0.0,
        y=62.0,
        z=10.0,
        fx=0.0,
        fy=1.0,
        heading=math.pi / 2.0,
        speed_mps=18.0,
        speed_kmh=64.8,
        forward_speed_mps=18.0,
        vehicle_subclass=9,
    )
    cmd_b, telem_b = ctrl.compute(st_bike, track, tracker, dt_s=1.0 / 30.0)
    assert telem_b.phase == PHASE_ARMED
    assert cmd_b.handbrake is False


def test_closed_loop_drift_sim_on_vinewood_hills_curvy_route() -> None:
    cfg = AutopilotConfig()
    graph = RoadGraph.load_from_dir(cfg.paths_dir)
    start = graph.nearest_node(1415.0, -780.0, z=85.0)
    goal = graph.nearest_node(866.0, -772.0, z=85.0)
    keys = graph.astar_route(
        start,
        goal,
        avoid_freeways=cfg.avoid_freeways,
        freeway_penalty=cfg.freeway_penalty,
    )
    poly, _lanes = graph.shifted_route_from_nodes(
        keys,
        lane_mode=cfg.lane_mode,
        right_lane_offset_m=cfg.right_lane_offset_m,
        oneway_multilane_offset_m=cfg.oneway_multilane_offset_m,
        smooth_corners=True,
    )
    res = run_drift_sim(poly, cfg, max_sim_s=95.0)
    assert res.arrived is True
    assert res.drift_events >= 1
    assert res.max_slip_deg >= 15.0
    assert res.countersteer_ticks > 0
    assert res.spinouts == 0
    assert res.rms_cte_m < 7.0
    assert res.max_cte_m < 20.0


def test_handling_db_detects_fwd_rwd_awd_and_fwd_w_space_overlap() -> None:
    cfg = AutopilotConfig()
    db = load_handling_db(cfg.paths_dir)
    assert db[420].drive_type == "F"   # TAXI (FWD)
    assert db[438].drive_type == "R"   # CABBIE (RWD)
    assert db[562].drive_type == "R"   # ELEGY (RWD)
    assert db[560].drive_type == "4"   # SULTAN (AWD)

    poly = [
        (0.0, 0.0, 10.0),
        (0.0, 40.0, 10.0),
        (0.0, 70.0, 10.0),
        (-25.0, 95.0, 10.0),
        (-70.0, 105.0, 10.0),
    ]
    tracker = RouteTracker(poly)
    ctrl = DriftController(cfg, handling_db=db)
    st_taxi = VehicleState(
        in_vehicle=True,
        x=0.0,
        y=62.0,
        z=10.0,
        fx=0.0,
        fy=1.0,
        heading=math.pi / 2.0,
        speed_mps=18.5,
        speed_kmh=66.6,
        forward_speed_mps=18.5,
        vx_mps=0.0,
        vy_mps=18.5,
        model_id=420,
    )
    track = tracker.update(st_taxi, cfg)
    cmd, telem = ctrl.compute(st_taxi, track, tracker, dt_s=1.0 / 30.0)
    assert telem.phase == PHASE_INITIATE
    assert telem.drive_type == "F"
    assert cmd.handbrake is True
    assert cmd.u_throttle == pytest.approx(1.0)

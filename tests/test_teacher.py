"""Tests for F8 driving-style teacher context extraction and behavioral analyzer."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from gta_autopilot.memory import NpcVehicle, VehicleState
from gta_autopilot.road_graph import EdgeMeta, RoadGraph, RoadNode
from gta_autopilot.teacher import (
    TEACH_FIELDS,
    analyze_driving_style,
    nearest_entity_context,
    nearest_road_context,
)


def test_nearest_road_and_entity_context() -> None:
    nodes = {
        (0, 0): RoadNode(0, 0, 0.0, 0.0, 10.0, 2.0, 1, 0),
        (0, 1): RoadNode(0, 1, 30.0, 0.0, 10.0, 2.0, 1, 0),
        (0, 2): RoadNode(0, 2, 30.0, 30.0, 10.0, 2.0, 1, 0),
    }
    adj = {(0, 0): [(0, 1)], (0, 1): [(0, 2)], (0, 2): []}
    meta = {
        ((0, 0), (0, 1)): EdgeMeta(fwd_lanes=1, opp_lanes=1),
        ((0, 1), (0, 2)): EdgeMeta(fwd_lanes=1, opp_lanes=1),
    }
    g = RoadGraph(nodes, adj, edge_meta=meta)

    st = VehicleState(
        in_vehicle=True, x=15.0, y=-2.4, z=10.0,
        fx=1.0, fy=0.0, heading=0.0, speed_mps=15.0, speed_kmh=54.0, forward_speed_mps=15.0,
    )
    rc = nearest_road_context(g, st)
    assert rc.right_offset_m == pytest.approx(2.4)
    assert rc.ahead_turn_deg == pytest.approx(90.0)
    assert rc.fwd_lanes == 1 and rc.opp_lanes == 1

    npcs = [
        NpcVehicle(x=35.0, y=-1.4, z=10.0, fx=1.0, fy=0.0, speed_mps=10.0, speed_kmh=36.0),
    ]
    ec = nearest_entity_context(st, npcs)
    assert ec.front_dist_m == pytest.approx(20.0)
    assert ec.front_lat_m == pytest.approx(-1.0)  # NPC is 1m to the LEFT of player (-2.4 vs -1.4)
    assert ec.front_same_dir == 1


def test_analyze_driving_style(tmp_path: Path) -> None:
    p = tmp_path / "teach.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(TEACH_FIELDS)
        for i in range(30):
            t = i / 30.0
            kw = 1 if (i % 6) < 4 else 0
            ka = 1 if (10 <= i <= 14) else 0
            ks = 1 if (20 <= i <= 23) else 0
            w.writerow([
                t, i * 1.0, -2.5, 10.0, 0.0, 72.0 if i < 20 else 40.0, 0.0, 0.0, 1.0 if kw else 0.0, 1.0 if ks else 0.0,
                kw, ka, ks, 0, 0,
                2.5, 0.0, 1, 1, 0, 5.0 if i < 18 else 45.0,
                16.0 if i >= 10 else 999.0, 0.5, 35.0, 1,
                16.0 if i >= 10 else 999.0, 16.0, 0.5, 35.0,
                1000.0 if i < 20 else 950.0, 72.0 if i < 20 else 40.0,
            ])
    prof = analyze_driving_style(p)
    assert prof["samples"] == 30
    assert prof["twoway_right_offset_p50_m"] == pytest.approx(2.5)
    assert prof["entity_dodge_left_count"] > 0
    assert prof["entity_brake_dist_p50_m"] == pytest.approx(16.0)
    assert prof["collision_events"] == 1
    assert prof["health_lost"] == pytest.approx(50.0)

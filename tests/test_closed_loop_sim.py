"""Closed-loop bicycle simulator tests on real GTA San Andreas road routes."""

from __future__ import annotations

from pathlib import Path

import pytest

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.road_graph import RoadGraph
from gta_autopilot.sim import run_closed_loop_sim

REAL_PATHS_DIR = Path("/home/toshi/Games/GTA San Andreas/data/Paths")


@pytest.mark.skipif(not REAL_PATHS_DIR.exists(), reason="Real GTA SA Paths directory absent")
def test_closed_loop_real_san_andreas_route_grove_to_downtown() -> None:
    cfg = AutopilotConfig()
    graph = RoadGraph.load_from_dir(REAL_PATHS_DIR)

    # Grove Street (2490, -1668) -> Downtown Los Santos / Pershing Square (1480, -1740)
    start_key = graph.nearest_node(2490.0, -1668.0, z=13.0)
    goal_key = graph.nearest_node(1480.0, -1740.0, z=13.0)
    route_keys = graph.astar_route(start_key, goal_key)
    polyline, _lanes = graph.shifted_route_from_nodes(
        route_keys,
        lane_mode=cfg.lane_mode,
        right_lane_offset_m=cfg.right_lane_offset_m,
        oneway_multilane_offset_m=cfg.oneway_multilane_offset_m,
        smooth_corners=True,
    )

    res = run_closed_loop_sim(polyline=polyline, cfg=cfg, max_sim_s=150.0)

    assert res.arrived is True
    assert res.rms_cte_m < 2.2
    assert res.max_cte_m < 6.0
    assert res.avg_tick_ms < 1.0  # performance proof for Toshi


@pytest.mark.skipif(not REAL_PATHS_DIR.exists(), reason="Real GTA SA Paths directory absent")
def test_closed_loop_winding_vinewood_hills_route() -> None:
    cfg = AutopilotConfig()
    graph = RoadGraph.load_from_dir(REAL_PATHS_DIR)

    # Winding Mulholland / Vinewood Hills curve segment
    start_key = graph.nearest_node(1415.0, -780.0, z=85.0)
    goal_key = graph.nearest_node(866.0, -772.0, z=85.0)
    route_keys = graph.astar_route(start_key, goal_key)
    polyline, _lanes = graph.shifted_route_from_nodes(
        route_keys,
        lane_mode=cfg.lane_mode,
        right_lane_offset_m=cfg.right_lane_offset_m,
        oneway_multilane_offset_m=cfg.oneway_multilane_offset_m,
        smooth_corners=True,
    )

    res = run_closed_loop_sim(polyline=polyline, cfg=cfg, max_sim_s=140.0)

    assert res.arrived is True
    assert res.rms_cte_m < 2.0
    assert res.max_cte_m < 4.0


@pytest.mark.skipif(not REAL_PATHS_DIR.exists(), reason="Real GTA SA Paths directory absent")
def test_closed_loop_sharp_switchback_route() -> None:
    cfg = AutopilotConfig()
    graph = RoadGraph.load_from_dir(REAL_PATHS_DIR)

    # Includes a 153-degree V-junction switchback in Vinewood Hills
    start_key = graph.nearest_node(1415.0, -780.0, z=85.0)
    goal_key = graph.nearest_node(850.0, -650.0, z=105.0)
    route_keys = graph.astar_route(start_key, goal_key)
    polyline, _lanes = graph.shifted_route_from_nodes(
        route_keys,
        lane_mode=cfg.lane_mode,
        right_lane_offset_m=cfg.right_lane_offset_m,
        oneway_multilane_offset_m=cfg.oneway_multilane_offset_m,
        smooth_corners=True,
    )

    res = run_closed_loop_sim(polyline=polyline, cfg=cfg, max_sim_s=140.0)

    assert res.arrived is True
    assert res.rms_cte_m < 2.4
    assert res.p95_cte_m < 2.5

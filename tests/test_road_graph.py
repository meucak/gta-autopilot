"""Tests for GTA SA NODES*.DAT road graph parser, spatial grid, and A* routing."""

from __future__ import annotations

import math
import struct
import time
from pathlib import Path

import pytest

from gta_autopilot.road_graph import EdgeMeta, RoadGraph, RoadNode, polyline_arc_lengths

REAL_PATHS_DIR = Path("/home/toshi/Games/GTA San Andreas/data/Paths")


def _pack_synthetic_nodes_file(path: Path) -> None:
    """Create a synthetic NODES0.DAT with 4 car nodes and 1 water node."""
    # Node 0: (0,0,10) -> link 0 -> Node 1
    # Node 1: (20,0,10) -> links to Node 0, Node 2
    # Node 2: (40,0,10) -> links to Node 1, Node 3
    # Node 3: (40,20,10) -> link to Node 2
    # Node 4: water node (bit 7 set) at (10,10,0) - must be filtered out
    coords = [
        (0, 0, 80, 0, 1, 1, (1 << 0)),       # area=0, node=0, linkId=0, cnt=1, flood=1
        (160, 0, 80, 1, 2, 1, (2 << 0)),     # area=0, node=1, linkId=1, cnt=2
        (320, 0, 80, 3, 2, 1, (2 << 0)),     # area=0, node=2, linkId=3, cnt=2
        (320, 160, 80, 5, 1, 1, (1 << 0)),   # area=0, node=3, linkId=5, cnt=1
        (80, 80, 0, 6, 0, 1, (1 << 7)),      # water node -> excluded
    ]
    links = [
        (0, 1),          # from 0
        (0, 0), (0, 2),  # from 1
        (0, 1), (0, 3),  # from 2
        (0, 2),          # from 3
    ]
    n_nodes = len(coords)
    n_veh = len(coords)
    n_ped = 0
    n_navi = 0
    n_links = len(links)

    buf = bytearray()
    buf += struct.pack("<5I", n_nodes, n_veh, n_ped, n_navi, n_links)
    for idx, (rx, ry, rz, lid, _cnt, flood, fl_base) in enumerate(coords):
        flags = fl_base | (_cnt & 0xF)
        buf += struct.pack(
            "<IIhhhHHHHBBI",
            0, 0, rx, ry, rz, 0, lid, 0, idx, 32, flood, flags
        )
    for ta, tn in links:
        buf += struct.pack("<HH", ta, tn)
    path.write_bytes(bytes(buf))


def test_parse_synthetic_nodes_and_astar(tmp_path: Path) -> None:
    _pack_synthetic_nodes_file(tmp_path / "NODES0.DAT")
    g = RoadGraph.load_from_dir(tmp_path)

    assert len(g.nodes) == 4  # water node excluded
    assert (0, 4) not in g.nodes
    assert g.nodes[(0, 0)].x == pytest.approx(0.0)
    assert g.nodes[(0, 3)].y == pytest.approx(20.0)

    # Nearest node query respects Z elevation
    assert g.nearest_node(19.0, 1.0, z=10.0) == (0, 1)

    route = g.astar_route((0, 0), (0, 3))
    assert route == [(0, 0), (0, 1), (0, 2), (0, 3)]

    pts = g.polyline_from_nodes(route)
    arc = polyline_arc_lengths(pts)
    assert arc[-1] == pytest.approx(60.0)


def test_free_cruise_prefers_straight_continuation() -> None:
    nodes = {
        (0, 0): RoadNode(0, 0, 0.0, 0.0, 10.0, 2.0, 1, 0),
        (0, 1): RoadNode(0, 1, 20.0, 0.0, 10.0, 2.0, 1, 0),
        (0, 2): RoadNode(0, 2, 40.0, 0.0, 10.0, 2.0, 1, 0),
        (0, 3): RoadNode(0, 3, 60.0, 0.0, 10.0, 2.0, 1, 0),
        (0, 4): RoadNode(0, 4, 20.0, 20.0, 10.0, 2.0, 1, 0),  # 90 deg side street
    }
    adj = {
        (0, 0): [(0, 1)],
        (0, 1): [(0, 0), (0, 4), (0, 2)],
        (0, 2): [(0, 1), (0, 3)],
        (0, 3): [(0, 2)],
        (0, 4): [(0, 1)],
    }
    g = RoadGraph(nodes, adj)
    path = g.free_cruise_path((0, 0), heading_rad=0.0, target_length_m=100.0)
    assert path == [(0, 0), (0, 1), (0, 2), (0, 3)]


@pytest.mark.skipif(not REAL_PATHS_DIR.exists(), reason="Real GTA SA Paths directory absent")
def test_real_san_andreas_graph_and_cross_map_astar() -> None:
    t0 = time.perf_counter()
    g = RoadGraph.load_from_dir(REAL_PATHS_DIR)
    load_s = time.perf_counter() - t0

    assert len(g.nodes) == 27083
    assert load_s < 2.0

    # Grove Street (2490, -1668) to Las Venturas Strip (2020, 1007)
    start = g.nearest_node(2490.0, -1668.0, z=13.0)
    goal = g.nearest_node(2020.0, 1007.0, z=10.0)

    t1 = time.perf_counter()
    route = g.astar_route(start, goal)
    astar_ms = (time.perf_counter() - t1) * 1000.0

    assert len(route) > 50
    assert route[0] == start
    assert route[-1] == goal
    assert astar_ms < 250.0  # fast cross-map planning

    pts = g.polyline_from_nodes(route)
    arc = polyline_arc_lengths(pts)
    assert arc[-1] > 2500.0
    for x, y, z in pts:
        assert math.isfinite(x) and math.isfinite(y) and math.isfinite(z)


def test_shifted_polyline_right_lane_vs_oneway_and_center() -> None:
    nodes = {
        (0, 0): RoadNode(0, 0, 0.0, 0.0, 10.0, 2.0, 1, 0),
        (0, 1): RoadNode(0, 1, 20.0, 0.0, 10.0, 2.0, 1, 0),
        (0, 2): RoadNode(0, 2, 40.0, 0.0, 10.0, 2.0, 1, 0),
    }
    adj = {(0, 0): [(0, 1)], (0, 1): [(0, 2)], (0, 2): []}

    # Two-way road (+X eastbound): right lane shifts South (-Y) by 2.6m
    g_twoway = RoadGraph(
        nodes,
        adj,
        edge_meta={
            ((0, 0), (0, 1)): EdgeMeta(fwd_lanes=1, opp_lanes=1),
            ((0, 1), (0, 2)): EdgeMeta(fwd_lanes=1, opp_lanes=1),
        },
    )
    shifted = g_twoway.shifted_polyline_from_nodes(
        [(0, 0), (0, 1), (0, 2)], lane_mode="right", right_lane_offset_m=2.6
    )
    assert [p[1] for p in shifted] == pytest.approx([-2.6, -2.6, -2.6])
    center = g_twoway.shifted_polyline_from_nodes(
        [(0, 0), (0, 1), (0, 2)], lane_mode="center", right_lane_offset_m=2.6
    )
    assert [p[1] for p in center] == pytest.approx([0.0, 0.0, 0.0])

    # Single-lane one-way road: stays centered (0.0)
    g_oneway = RoadGraph(
        nodes,
        adj,
        edge_meta={
            ((0, 0), (0, 1)): EdgeMeta(fwd_lanes=1, opp_lanes=0),
            ((0, 1), (0, 2)): EdgeMeta(fwd_lanes=1, opp_lanes=0),
        },
    )
    shifted_ow = g_oneway.shifted_polyline_from_nodes(
        [(0, 0), (0, 1), (0, 2)], lane_mode="right", right_lane_offset_m=2.6
    )
    assert [p[1] for p in shifted_ow] == pytest.approx([0.0, 0.0, 0.0])


@pytest.mark.skipif(not REAL_PATHS_DIR.exists(), reason="Real GTA SA Paths directory absent")
def test_real_san_andreas_cnavinode_oneway_lanes() -> None:
    g = RoadGraph.load_from_dir(REAL_PATHS_DIR)
    # Verified in NODES12.DAT: (12,4)->(12,6) is legal 2-lane one-way, (12,4)->(12,65) is wrong-way
    em_ok = g.edge_meta[((12, 4), (12, 6))]
    em_wrong = g.edge_meta[((12, 4), (12, 65))]
    assert em_ok.fwd_lanes == 2 and em_ok.opp_lanes == 0
    assert em_wrong.fwd_lanes == 0 and em_wrong.opp_lanes == 2


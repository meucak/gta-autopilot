"""GTA San Andreas NODES*.DAT parser, CNaviNode lane metadata, spatial hash, and A* router."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq
import math
from pathlib import Path
import struct
from typing import Dict, Iterable, List, Optional, Tuple

NodeKey = Tuple[int, int]  # (area_id, node_id)
EdgeKey = Tuple[NodeKey, NodeKey]
Point3D = Tuple[float, float, float]

_HEADER_STRUCT = struct.Struct("<5I")
_NODE_STRUCT = struct.Struct("<IIhhhHHHHBBI")
_NAVI_STRUCT = struct.Struct("<hhHHbbI")
_LINK_STRUCT = struct.Struct("<HH")
_NAVI_LINK_STRUCT = struct.Struct("<H")
_WATER_FLAG_BIT = 1 << 7


@dataclass(frozen=True, slots=True)
class RoadNode:
    """Single drivable road node from GTA SA NODES*.DAT."""

    area_id: int
    node_id: int
    x: float
    y: float
    z: float
    width: float
    flood_fill: int
    flags: int


@dataclass(frozen=True, slots=True)
class EdgeMeta:
    """Directional lane counts for a directed road graph edge (u -> v)."""

    fwd_lanes: int = 1
    opp_lanes: int = 1

    @property
    def is_wrong_way(self) -> bool:
        return self.fwd_lanes == 0 and self.opp_lanes > 0


@dataclass(frozen=True, slots=True)
class _NaviEntry:
    dir_x: float
    dir_y: float
    left_lanes: int
    right_lanes: int


def polyline_arc_lengths(points: List[Point3D]) -> List[float]:
    """Return cumulative 2D arc-length along a 3D polyline starting at 0.0."""
    if not points:
        return []
    acc = [0.0]
    for i in range(1, len(points)):
        dx = points[i][0] - points[i - 1][0]
        dy = points[i][1] - points[i - 1][1]
        acc.append(acc[-1] + math.hypot(dx, dy))
    return acc


def _unit_dir_2d(a: RoadNode, b: RoadNode) -> Optional[Tuple[float, float]]:
    dx = b.x - a.x
    dy = b.y - a.y
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return None
    return (dx / dist, dy / dist)


class RoadGraph:
    """Connected San Andreas vehicle road graph with lane metadata and A* routing."""

    def __init__(
        self,
        nodes: Dict[NodeKey, RoadNode],
        adj: Dict[NodeKey, List[NodeKey]],
        edge_meta: Optional[Dict[EdgeKey, EdgeMeta]] = None,
        cell_size: float = 50.0,
    ) -> None:
        self.nodes = nodes
        self.adj = adj
        self.edge_meta: Dict[EdgeKey, EdgeMeta] = edge_meta if edge_meta is not None else {}
        self.cell_size = cell_size
        self._grid: Dict[Tuple[int, int], List[NodeKey]] = defaultdict(list)
        for key, node in nodes.items():
            cx = int(math.floor(node.x / cell_size))
            cy = int(math.floor(node.y / cell_size))
            self._grid[(cx, cy)].append(key)

    @classmethod
    def load_from_dir(cls, paths_dir: str | Path) -> RoadGraph:
        """Parse all NODES*.DAT files under paths_dir including CNaviNode lane metadata."""
        pdir = Path(paths_dir)
        files = sorted(pdir.glob("NODES*.DAT"))
        if not files:
            raise FileNotFoundError(f"No NODES*.DAT files found in {pdir}")

        nodes: Dict[NodeKey, RoadNode] = {}
        raw_links: Dict[NodeKey, List[Tuple[NodeKey, Optional[Tuple[int, int]]]]] = {}
        navis: Dict[Tuple[int, int], _NaviEntry] = {}

        for fpath in files:
            data = fpath.read_bytes()
            if len(data) < _HEADER_STRUCT.size:
                raise ValueError(f"Truncated NODES file: {fpath}")
            num_nodes, num_veh, _num_ped, num_navi, num_links = _HEADER_STRUCT.unpack_from(data, 0)
            navi_off = _HEADER_STRUCT.size + num_nodes * _NODE_STRUCT.size
            links_off = navi_off + num_navi * _NAVI_STRUCT.size
            nlinks_off = links_off + num_links * _LINK_STRUCT.size + 768
            if len(data) < links_off + num_links * _LINK_STRUCT.size:
                raise ValueError(f"Corrupt or truncated NODES payload: {fpath}")
            has_nlinks = len(data) >= nlinks_off + num_links * _NAVI_LINK_STRUCT.size

            file_area_id: Optional[int] = None
            for i in range(num_veh):
                off = _HEADER_STRUCT.size + i * _NODE_STRUCT.size
                rec = _NODE_STRUCT.unpack_from(data, off)
                rx, ry, rz = rec[2], rec[3], rec[4]
                link_id = rec[6]
                area_id = rec[7]
                node_id = rec[8]
                width_raw = rec[9]
                flood_fill = rec[10]
                flags = rec[11]
                if file_area_id is None:
                    file_area_id = area_id

                if (flags & _WATER_FLAG_BIT) != 0 or flood_fill != 1:
                    continue

                key = (area_id, node_id)
                nodes[key] = RoadNode(
                    area_id=area_id,
                    node_id=node_id,
                    x=rx / 8.0,
                    y=ry / 8.0,
                    z=rz / 8.0,
                    width=width_raw / 16.0,
                    flood_fill=flood_fill,
                    flags=flags,
                )

                link_cnt = flags & 0xF
                nbrs: List[Tuple[NodeKey, Optional[Tuple[int, int]]]] = []
                for k in range(link_cnt):
                    lo = links_off + (link_id + k) * _LINK_STRUCT.size
                    if lo + _LINK_STRUCT.size <= len(data):
                        ta, tn = _LINK_STRUCT.unpack_from(data, lo)
                        navi_ref: Optional[Tuple[int, int]] = None
                        if has_nlinks:
                            nl_val = _NAVI_LINK_STRUCT.unpack_from(
                                data, nlinks_off + (link_id + k) * _NAVI_LINK_STRUCT.size
                            )[0]
                            navi_ref = ((nl_val >> 10) & 0x3F, nl_val & 0x3FF)
                        nbrs.append(((ta, tn), navi_ref))
                raw_links[key] = nbrs

            if file_area_id is not None:
                for ni in range(num_navi):
                    _nx, _ny, _ta, _tn, dx, dy, nfl = _NAVI_STRUCT.unpack_from(
                        data, navi_off + ni * _NAVI_STRUCT.size
                    )
                    navis[(file_area_id, ni)] = _NaviEntry(
                        dir_x=dx / 100.0,
                        dir_y=dy / 100.0,
                        left_lanes=(nfl >> 8) & 0x7,
                        right_lanes=(nfl >> 11) & 0x7,
                    )

        adj: Dict[NodeKey, List[NodeKey]] = {}
        edge_meta: Dict[EdgeKey, EdgeMeta] = {}

        for key, nbrs in raw_links.items():
            u_node = nodes[key]
            valid_nbrs: List[NodeKey] = []
            for nb, navi_ref in nbrs:
                if nb not in nodes or nb == key:
                    continue
                valid_nbrs.append(nb)
                meta = EdgeMeta(1, 1)
                if navi_ref is not None:
                    nv = navis.get(navi_ref)
                    if nv is not None:
                        udir = _unit_dir_2d(u_node, nodes[nb])
                        if udir is not None:
                            dot = udir[0] * nv.dir_x + udir[1] * nv.dir_y
                            if dot >= 0.0:
                                meta = EdgeMeta(fwd_lanes=nv.right_lanes, opp_lanes=nv.left_lanes)
                            else:
                                meta = EdgeMeta(fwd_lanes=nv.left_lanes, opp_lanes=nv.right_lanes)
                edge_meta[(key, nb)] = meta
            adj[key] = valid_nbrs

        return cls(nodes, adj, edge_meta=edge_meta)

    def get_edge_meta(self, u: NodeKey, v: NodeKey) -> EdgeMeta:
        return self.edge_meta.get((u, v), EdgeMeta(1, 1))

    def nearest_node(
        self,
        x: float,
        y: float,
        z: Optional[float] = None,
        z_weight: float = 3.0,
        max_ring: int = 20,
    ) -> NodeKey:
        """Find nearest road node, penalizing Z difference to disambiguate bridges/tunnels."""
        if not self.nodes:
            raise ValueError("RoadGraph is empty")

        cx = int(math.floor(x / self.cell_size))
        cy = int(math.floor(y / self.cell_size))

        best_key: Optional[NodeKey] = None
        best_cost = float("inf")

        for ring in range(0, max_ring + 1):
            candidates: List[NodeKey] = []
            for ix in range(cx - ring, cx + ring + 1):
                for iy in range(cy - ring, cy + ring + 1):
                    if ring > 0 and abs(ix - cx) < ring and abs(iy - cy) < ring:
                        continue
                    cell = self._grid.get((ix, iy))
                    if cell:
                        candidates.extend(cell)

            for key in candidates:
                n = self.nodes[key]
                dx = n.x - x
                dy = n.y - y
                dz = ((n.z - z) * z_weight) if z is not None else 0.0
                cost = dx * dx + dy * dy + dz * dz
                if cost < best_cost:
                    best_cost = cost
                    best_key = key

            if best_key is not None and ring * self.cell_size > math.sqrt(best_cost) + self.cell_size:
                return best_key

        if best_key is not None:
            return best_key

        return min(
            self.nodes.keys(),
            key=lambda k: (self.nodes[k].x - x) ** 2
            + (self.nodes[k].y - y) ** 2
            + ((((self.nodes[k].z - z) * z_weight) ** 2) if z is not None else 0.0),
        )

    def astar_route(
        self,
        start: NodeKey,
        goal: NodeKey,
        turn_penalty: float = 4.0,
        wrong_way_penalty: float = 600.0,
    ) -> List[NodeKey]:
        """Compute shortest legal drivable path between start and goal using A*."""
        if start not in self.nodes or goal not in self.nodes:
            raise KeyError("Start or goal node not in RoadGraph")
        if start == goal:
            return [start]

        gn = self.nodes[goal]
        nodes = self.nodes
        adj = self.adj

        def heuristic(k: NodeKey) -> float:
            n = nodes[k]
            return math.sqrt((n.x - gn.x) ** 2 + (n.y - gn.y) ** 2 + (n.z - gn.z) ** 2)

        open_heap: List[Tuple[float, float, NodeKey]] = [(heuristic(start), 0.0, start)]
        g_score: Dict[NodeKey, float] = {start: 0.0}
        came_from: Dict[NodeKey, NodeKey] = {}
        closed: set[NodeKey] = set()

        while open_heap:
            _f, cur_g, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            if cur == goal:
                path = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    path.append(cur)
                path.reverse()
                return path
            closed.add(cur)

            cur_node = nodes[cur]
            prev = came_from.get(cur)
            prev_dir = _unit_dir_2d(nodes[prev], cur_node) if prev is not None else None

            for nb in adj.get(cur, ()):
                if nb in closed:
                    continue
                nb_node = nodes[nb]
                step = math.sqrt(
                    (nb_node.x - cur_node.x) ** 2
                    + (nb_node.y - cur_node.y) ** 2
                    + (nb_node.z - cur_node.z) ** 2
                )
                penalty = 0.0
                if self.get_edge_meta(cur, nb).is_wrong_way:
                    penalty += wrong_way_penalty
                if prev_dir is not None and turn_penalty > 0.0:
                    ndir = _unit_dir_2d(cur_node, nb_node)
                    if ndir is not None:
                        dot = max(-1.0, min(1.0, prev_dir[0] * ndir[0] + prev_dir[1] * ndir[1]))
                        if dot < 0.7:
                            penalty += turn_penalty * (1.0 - dot)

                tentative_g = cur_g + step + penalty
                if tentative_g < g_score.get(nb, float("inf")):
                    g_score[nb] = tentative_g
                    came_from[nb] = cur
                    heapq.heappush(open_heap, (tentative_g + heuristic(nb), tentative_g, nb))

        return []

    def free_cruise_path(
        self,
        start: NodeKey,
        heading_rad: float,
        target_length_m: float = 180.0,
    ) -> List[NodeKey]:
        """Extend a smooth legal forward path from start aligned with heading_rad."""
        if start not in self.nodes:
            raise KeyError("Start node not in RoadGraph")

        path: List[NodeKey] = [start]
        visited = {start}
        cur_dir = (math.cos(heading_rad), math.sin(heading_rad))
        acc_len = 0.0

        while acc_len < target_length_m:
            cur = path[-1]
            cur_node = self.nodes[cur]
            candidates = [nb for nb in self.adj.get(cur, ()) if nb not in visited]
            legal = [nb for nb in candidates if not self.get_edge_meta(cur, nb).is_wrong_way]
            pool = legal if legal else candidates

            best_nb: Optional[NodeKey] = None
            best_dot = -2.0
            for nb in pool:
                ndir = _unit_dir_2d(cur_node, self.nodes[nb])
                if ndir is None:
                    continue
                dot = cur_dir[0] * ndir[0] + cur_dir[1] * ndir[1]
                if dot > best_dot:
                    best_dot = dot
                    best_nb = nb

            if best_nb is None or (len(path) > 1 and best_dot < -0.5):
                break

            next_node = self.nodes[best_nb]
            seg_len = math.hypot(next_node.x - cur_node.x, next_node.y - cur_node.y)
            ndir = _unit_dir_2d(cur_node, next_node)
            if ndir is not None:
                cur_dir = ndir
            path.append(best_nb)
            visited.add(best_nb)
            acc_len += seg_len

        return path

    def polyline_from_nodes(self, keys: Iterable[NodeKey]) -> List[Point3D]:
        """Convert a sequence of node keys into 3D world coordinates."""
        return [(self.nodes[k].x, self.nodes[k].y, self.nodes[k].z) for k in keys]

    def shifted_polyline_from_nodes(
        self,
        keys: Iterable[NodeKey],
        lane_mode: str = "right",
        right_lane_offset_m: float = 2.6,
        oneway_multilane_offset_m: float = 1.8,
    ) -> List[Point3D]:
        """Return 3D polyline shifted into the right-hand driving lane when lane_mode=='right'."""
        key_list = list(keys)
        pts = self.polyline_from_nodes(key_list)
        if lane_mode != "right" or len(pts) < 2:
            return pts

        seg_offsets: List[Tuple[float, float]] = []
        seg_mags: List[float] = []
        for i in range(len(key_list) - 1):
            u, v = key_list[i], key_list[i + 1]
            p0, p1 = pts[i], pts[i + 1]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            length = math.hypot(dx, dy)
            if length < 1e-6:
                seg_offsets.append((0.0, 0.0))
                seg_mags.append(0.0)
                continue
            tx, ty = dx / length, dy / length
            # Right-hand normal of tangent (tx, ty) is (ty, -tx)
            rx, ry = ty, -tx
            meta = self.get_edge_meta(u, v)
            if meta.opp_lanes > 0 and meta.fwd_lanes >= 1:
                off = right_lane_offset_m
            elif meta.opp_lanes == 0 and meta.fwd_lanes >= 2:
                off = oneway_multilane_offset_m
            else:
                off = 0.0
            seg_offsets.append((rx * off, ry * off))
            seg_mags.append(off)

        out: List[Point3D] = []
        n = len(pts)
        for i in range(n):
            x, y, z = pts[i]
            if i == 0:
                ox, oy = seg_offsets[0]
            elif i == n - 1:
                ox, oy = seg_offsets[-1]
            else:
                ax, ay = seg_offsets[i - 1]
                bx, by = seg_offsets[i]
                ox = 0.5 * (ax + bx)
                oy = 0.5 * (ay + by)
                mag = math.hypot(ox, oy)
                max_off = max(seg_mags[i - 1], seg_mags[i]) * 1.35
                if mag > max_off > 0.0:
                    scale = max_off / mag
                    ox *= scale
                    oy *= scale
            out.append((x + ox, y + oy, z))
        return out

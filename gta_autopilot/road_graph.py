"""GTA San Andreas NODES*.DAT parser, 2D spatial hash index, and A* router."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq
import math
from pathlib import Path
import struct
from typing import Dict, Iterable, List, Optional, Tuple

NodeKey = Tuple[int, int]  # (area_id, node_id)
Point3D = Tuple[float, float, float]

_HEADER_STRUCT = struct.Struct("<5I")
_NODE_STRUCT = struct.Struct("<IIhhhHHHHBBI")
_LINK_STRUCT = struct.Struct("<HH")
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
    """Connected San Andreas vehicle road graph with O(1) spatial hash lookup and A*."""

    def __init__(
        self,
        nodes: Dict[NodeKey, RoadNode],
        adj: Dict[NodeKey, List[NodeKey]],
        cell_size: float = 50.0,
    ) -> None:
        self.nodes = nodes
        self.adj = adj
        self.cell_size = cell_size
        self._grid: Dict[Tuple[int, int], List[NodeKey]] = defaultdict(list)
        for key, node in nodes.items():
            cx = int(math.floor(node.x / cell_size))
            cy = int(math.floor(node.y / cell_size))
            self._grid[(cx, cy)].append(key)

    @classmethod
    def load_from_dir(cls, paths_dir: str | Path) -> RoadGraph:
        """Parse all NODES*.DAT files under paths_dir into the drivable car road network."""
        pdir = Path(paths_dir)
        files = sorted(pdir.glob("NODES*.DAT"))
        if not files:
            raise FileNotFoundError(f"No NODES*.DAT files found in {pdir}")

        nodes: Dict[NodeKey, RoadNode] = {}
        raw_links: Dict[NodeKey, List[NodeKey]] = {}

        for fpath in files:
            data = fpath.read_bytes()
            if len(data) < _HEADER_STRUCT.size:
                raise ValueError(f"Truncated NODES file: {fpath}")
            num_nodes, num_veh, _num_ped, num_navi, num_links = _HEADER_STRUCT.unpack_from(data, 0)
            links_off = _HEADER_STRUCT.size + num_nodes * _NODE_STRUCT.size + num_navi * 14
            expected_min = links_off + num_links * _LINK_STRUCT.size
            if len(data) < expected_min:
                raise ValueError(f"Corrupt or truncated NODES payload: {fpath}")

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

                # Exclude water/boat nodes and non-main-road disconnected fragments.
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
                nbrs: List[NodeKey] = []
                for k in range(link_cnt):
                    lo = links_off + (link_id + k) * _LINK_STRUCT.size
                    if lo + _LINK_STRUCT.size <= len(data):
                        ta, tn = _LINK_STRUCT.unpack_from(data, lo)
                        nbrs.append((ta, tn))
                raw_links[key] = nbrs

        adj: Dict[NodeKey, List[NodeKey]] = {}
        for key, nbrs in raw_links.items():
            adj[key] = [nb for nb in nbrs if nb in nodes and nb != key]

        return cls(nodes, adj)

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

            # Once we found candidates and checked one extra ring beyond minimum distance, stop.
            if best_key is not None and ring * self.cell_size > math.sqrt(best_cost) + self.cell_size:
                return best_key

        if best_key is not None:
            return best_key

        # Fallback full scan for far-out coordinates (e.g., deep ocean)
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
    ) -> List[NodeKey]:
        """Compute shortest drivable path between start and goal using A*."""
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
                if prev_dir is not None and turn_penalty > 0.0:
                    ndir = _unit_dir_2d(cur_node, nb_node)
                    if ndir is not None:
                        dot = max(-1.0, min(1.0, prev_dir[0] * ndir[0] + prev_dir[1] * ndir[1]))
                        if dot < 0.7:
                            penalty = turn_penalty * (1.0 - dot)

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
        """Extend a smooth forward path from start aligned with heading_rad."""
        if start not in self.nodes:
            raise KeyError("Start node not in RoadGraph")

        path: List[NodeKey] = [start]
        visited = {start}
        cur_dir = (math.cos(heading_rad), math.sin(heading_rad))
        acc_len = 0.0

        while acc_len < target_length_m:
            cur = path[-1]
            cur_node = self.nodes[cur]
            best_nb: Optional[NodeKey] = None
            best_dot = -2.0

            for nb in self.adj.get(cur, ()):
                if nb in visited:
                    continue
                ndir = _unit_dir_2d(cur_node, self.nodes[nb])
                if ndir is None:
                    continue
                dot = cur_dir[0] * ndir[0] + cur_dir[1] * ndir[1]
                # Avoid immediate U-turns unless dead-end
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

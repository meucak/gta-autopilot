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

    @property
    def is_highway(self) -> bool:
        """True when node has GTA SA highway/freeway flag nibble (0x2000)."""
        return ((self.flags >> 12) & 0xF) == 2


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
                                meta = EdgeMeta(fwd_lanes=nv.left_lanes, opp_lanes=nv.right_lanes)
                            else:
                                meta = EdgeMeta(fwd_lanes=nv.right_lanes, opp_lanes=nv.left_lanes)
                edge_meta[(key, nb)] = meta
            adj[key] = valid_nbrs

        return cls(nodes, adj, edge_meta=edge_meta)

    def get_edge_meta(self, u: NodeKey, v: NodeKey) -> EdgeMeta:
        return self.edge_meta.get((u, v), EdgeMeta(1, 1))

    def _heading_cost_penalty(self, key: NodeKey, hx: float, hy: float) -> float:
        u = self.nodes[key]
        best_align: Optional[float] = None
        for nb in self.adj.get(key, ()):
            if self.get_edge_meta(key, nb).is_wrong_way:
                continue
            udir = _unit_dir_2d(u, self.nodes[nb])
            if udir is None:
                continue
            align = udir[0] * hx + udir[1] * hy
            if best_align is None or align > best_align:
                best_align = align
        if best_align is not None and best_align < -0.25:
            return 400.0
        return 0.0

    def nearest_node(
        self,
        x: float,
        y: float,
        z: Optional[float] = None,
        z_weight: float = 3.0,
        max_ring: int = 20,
        heading_rad: Optional[float] = None,
    ) -> NodeKey:
        """Find nearest road node, penalizing Z difference and opposing one-way carriageways."""
        if not self.nodes:
            raise ValueError("RoadGraph is empty")

        cx = int(math.floor(x / self.cell_size))
        cy = int(math.floor(y / self.cell_size))
        hx = math.cos(heading_rad) if heading_rad is not None else 0.0
        hy = math.sin(heading_rad) if heading_rad is not None else 0.0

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
                if heading_rad is not None:
                    cost += self._heading_cost_penalty(key, hx, hy)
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
            + ((((self.nodes[k].z - z) * z_weight) ** 2) if z is not None else 0.0)
            + (self._heading_cost_penalty(k, hx, hy) if heading_rad is not None else 0.0),
        )

    def astar_route(
        self,
        start: NodeKey,
        goal: NodeKey,
        turn_penalty: float = 4.0,
        wrong_way_penalty: float = 600.0,
        avoid_freeways: bool = True,
        freeway_penalty: float = 90.0,
        freeway_cost_multiplier: float = 4.0,
    ) -> List[NodeKey]:
        """Compute shortest legal drivable path between start and goal using A*."""
        if start not in self.nodes or goal not in self.nodes:
            raise KeyError("Start or goal node not in RoadGraph")
        if start == goal:
            return [start]

        gn = self.nodes[goal]
        sn = self.nodes[start]
        nodes = self.nodes
        adj = self.adj
        edge_meta = self.edge_meta
        sqrt = math.sqrt
        heappop = heapq.heappop
        heappush = heapq.heappush
        inf = float("inf")
        gx, gy, gz = gn.x, gn.y, gn.z
        fw_mult = freeway_cost_multiplier - 1.0

        h0 = sqrt((sn.x - gx) ** 2 + (sn.y - gy) ** 2 + (sn.z - gz) ** 2)
        open_heap: List[Tuple[float, float, NodeKey]] = [(h0, 0.0, start)]
        g_score: Dict[NodeKey, float] = {start: 0.0}
        came_from: Dict[NodeKey, NodeKey] = {}
        closed: set[NodeKey] = set()

        while open_heap:
            _f, cur_g, cur = heappop(open_heap)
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
            cur_x, cur_y, cur_z = cur_node.x, cur_node.y, cur_node.z
            cur_hwy = ((cur_node.flags >> 12) & 0xF) == 2

            prev = came_from.get(cur)
            has_prev = False
            prev_dx = 0.0
            prev_dy = 0.0
            if prev is not None and turn_penalty > 0.0:
                pn = nodes[prev]
                pdx = cur_x - pn.x
                pdy = cur_y - pn.y
                pd2 = pdx * pdx + pdy * pdy
                if pd2 >= 1e-12:
                    pinv = 1.0 / sqrt(pd2)
                    prev_dx = pdx * pinv
                    prev_dy = pdy * pinv
                    has_prev = True

            for nb in adj.get(cur, ()):
                if nb in closed:
                    continue
                nb_node = nodes[nb]
                dx = nb_node.x - cur_x
                dy = nb_node.y - cur_y
                dz = nb_node.z - cur_z
                d2 = dx * dx + dy * dy
                step = sqrt(d2 + dz * dz)

                penalty = 0.0
                em = edge_meta.get((cur, nb))
                if em is not None and em.fwd_lanes == 0 and em.opp_lanes > 0:
                    penalty += wrong_way_penalty
                if avoid_freeways and (cur_hwy or ((nb_node.flags >> 12) & 0xF) == 2):
                    penalty += step * fw_mult + freeway_penalty
                if has_prev and d2 >= 1e-12:
                    inv_d = 1.0 / sqrt(d2)
                    dot = (prev_dx * dx + prev_dy * dy) * inv_d
                    if dot < -1.0:
                        dot = -1.0
                    elif dot > 1.0:
                        dot = 1.0
                    if dot < 0.7:
                        penalty += turn_penalty * (1.0 - dot)

                tentative_g = cur_g + step + penalty
                if tentative_g < g_score.get(nb, inf):
                    g_score[nb] = tentative_g
                    came_from[nb] = cur
                    h_nb = sqrt((nb_node.x - gx) ** 2 + (nb_node.y - gy) ** 2 + (nb_node.z - gz) ** 2)
                    heappush(open_heap, (tentative_g + h_nb, tentative_g, nb))

        return []

    def free_cruise_path(
        self,
        start: NodeKey,
        heading_rad: float,
        target_length_m: float = 180.0,
        avoid_freeways: bool = True,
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
            if avoid_freeways:
                legal_surface = [nb for nb in legal if not self.nodes[nb].is_highway]
                pool = legal_surface if legal_surface else (legal if legal else candidates)
            else:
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

    def shifted_route_with_meta(
        self,
        keys: Iterable[NodeKey],
        lane_mode: str = "right",
        right_lane_offset_m: float = 2.4,
        oneway_multilane_offset_m: float = 1.6,
        smooth_corners: bool = True,
    ) -> Tuple[List[Point3D], List[int], List[bool]]:
        """Return (3D polyline, per-segment fwd_lanes, per-segment is_highway) in legal right lane."""
        key_list = list(keys)
        pts = self.polyline_from_nodes(key_list)
        if len(pts) < 2:
            return pts, [], []

        seg_lanes: List[int] = []
        seg_hwys: List[bool] = []
        seg_offsets: List[Tuple[float, float]] = []
        seg_mags: List[float] = []
        for i in range(len(key_list) - 1):
            u, v = key_list[i], key_list[i + 1]
            meta = self.get_edge_meta(u, v)
            seg_lanes.append(max(1, meta.fwd_lanes))
            seg_hwys.append(self.nodes[u].is_highway or self.nodes[v].is_highway)

            if lane_mode != "right":
                seg_offsets.append((0.0, 0.0))
                seg_mags.append(0.0)
                continue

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
            if meta.opp_lanes > 0 and meta.fwd_lanes >= 1:
                off = right_lane_offset_m
            elif meta.opp_lanes == 0 and meta.fwd_lanes >= 2:
                off = oneway_multilane_offset_m
            else:
                off = 0.0
            seg_offsets.append((rx * off, ry * off))
            seg_mags.append(off)

        if lane_mode == "right":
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
        else:
            out = pts

        if smooth_corners and len(out) >= 3:
            return smooth_corners_bezier_meta(out, seg_lanes=seg_lanes, seg_highways=seg_hwys)
        return out, seg_lanes, seg_hwys

    def shifted_route_from_nodes(
        self,
        keys: Iterable[NodeKey],
        lane_mode: str = "right",
        right_lane_offset_m: float = 2.4,
        oneway_multilane_offset_m: float = 1.6,
        smooth_corners: bool = True,
    ) -> Tuple[List[Point3D], List[int]]:
        """Return (3D polyline, per-segment fwd_lanes) shifted into legal right lane."""
        pts, lanes, _hwys = self.shifted_route_with_meta(
            keys,
            lane_mode=lane_mode,
            right_lane_offset_m=right_lane_offset_m,
            oneway_multilane_offset_m=oneway_multilane_offset_m,
            smooth_corners=smooth_corners,
        )
        return pts, lanes

    def shifted_polyline_from_nodes(
        self,
        keys: Iterable[NodeKey],
        lane_mode: str = "right",
        right_lane_offset_m: float = 2.4,
        oneway_multilane_offset_m: float = 1.6,
        smooth_corners: bool = False,
    ) -> List[Point3D]:
        """Return 3D polyline shifted into the right-hand driving lane when lane_mode=='right'."""
        pts, _lanes, _hwys = self.shifted_route_with_meta(
            keys,
            lane_mode=lane_mode,
            right_lane_offset_m=right_lane_offset_m,
            oneway_multilane_offset_m=oneway_multilane_offset_m,
            smooth_corners=smooth_corners,
        )
        return pts


def smooth_corners_bezier_meta(
    points: List[Point3D],
    seg_lanes: Optional[List[int]] = None,
    seg_highways: Optional[List[bool]] = None,
    max_fillet_m: float = 7.5,
    samples: int = 4,
) -> Tuple[List[Point3D], List[int], List[bool]]:
    """Replace sharp polyline corners (>12 deg) with smooth quadratic Bezier fillets."""
    n = len(points)
    if n < 3:
        lanes = list(seg_lanes) if seg_lanes is not None else [1] * max(0, n - 1)
        hwys = list(seg_highways) if seg_highways is not None else [False] * max(0, n - 1)
        return list(points), lanes, hwys

    in_lanes = list(seg_lanes) if seg_lanes is not None else [1] * (n - 1)
    in_hwys = list(seg_highways) if seg_highways is not None else [False] * (n - 1)
    out_pts: List[Point3D] = [points[0]]
    out_lanes: List[int] = []
    out_hwys: List[bool] = []

    def _append_pt(pt: Point3D, lane_cnt: int, hwy: bool) -> None:
        prev = out_pts[-1]
        if math.hypot(pt[0] - prev[0], pt[1] - prev[1]) > 0.2:
            out_pts.append(pt)
            out_lanes.append(lane_cnt)
            out_hwys.append(hwy)

    for i in range(1, n - 1):
        p_prev = points[i - 1]
        p_cur = points[i]
        p_next = points[i + 1]
        l1 = math.hypot(p_cur[0] - p_prev[0], p_cur[1] - p_prev[1])
        l2 = math.hypot(p_next[0] - p_cur[0], p_next[1] - p_cur[1])
        lane1, lane2 = in_lanes[i - 1], in_lanes[i]
        hwy1, hwy2 = in_hwys[i - 1], in_hwys[i]

        if l1 >= 4.0 and l2 >= 4.0:
            u1x, u1y, u1z = (p_cur[0] - p_prev[0]) / l1, (p_cur[1] - p_prev[1]) / l1, (p_cur[2] - p_prev[2]) / l1
            u2x, u2y, u2z = (p_next[0] - p_cur[0]) / l2, (p_next[1] - p_cur[1]) / l2, (p_next[2] - p_cur[2]) / l2
            dot = max(-1.0, min(1.0, u1x * u2x + u1y * u2y))
            if dot < 0.978:  # > ~12 degrees
                d1 = min(l1 * 0.35, max_fillet_m)
                d2 = min(l2 * 0.35, max_fillet_m)
                ax, ay, az = p_cur[0] - d1 * u1x, p_cur[1] - d1 * u1y, p_cur[2] - d1 * u1z
                bx, by, bz = p_cur[0] + d2 * u2x, p_cur[1] + d2 * u2y, p_cur[2] + d2 * u2z
                for k in range(samples + 1):
                    t = k / samples
                    mt = 1.0 - t
                    qx = mt * mt * ax + 2.0 * mt * t * p_cur[0] + t * t * bx
                    qy = mt * mt * ay + 2.0 * mt * t * p_cur[1] + t * t * by
                    qz = mt * mt * az + 2.0 * mt * t * p_cur[2] + t * t * bz
                    _append_pt((qx, qy, qz), lane1 if t <= 0.5 else lane2, hwy1 if t <= 0.5 else hwy2)
                continue

        _append_pt(p_cur, lane1, hwy1)

    _append_pt(points[-1], in_lanes[-1], in_hwys[-1])
    if len(out_pts) == 1:
        out_pts.append(points[-1])
        out_lanes.append(in_lanes[-1])
        out_hwys.append(in_hwys[-1])
    return out_pts, out_lanes, out_hwys


def smooth_corners_bezier(
    points: List[Point3D],
    seg_lanes: Optional[List[int]] = None,
    max_fillet_m: float = 7.5,
    samples: int = 4,
) -> Tuple[List[Point3D], List[int]]:
    """Replace sharp polyline corners (>12 deg) with smooth quadratic Bezier fillets."""
    pts, lanes, _hwys = smooth_corners_bezier_meta(
        points,
        seg_lanes=seg_lanes,
        max_fillet_m=max_fillet_m,
        samples=samples,
    )
    return pts, lanes

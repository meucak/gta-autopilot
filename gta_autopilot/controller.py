"""Route tracking, curvature speed planning, centerline steering, and stuck recovery."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.memory import NpcPed, NpcVehicle, VehicleState
from gta_autopilot.road_graph import Point3D, polyline_arc_lengths


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def menger_curvature_2d(p0: Point3D, p1: Point3D, p2: Point3D) -> float:
    """Unsigned 2D Menger curvature (1/R in 1/m) defined by three polyline vertices."""
    ax, ay = p1[0] - p0[0], p1[1] - p0[1]
    bx, by = p2[0] - p1[0], p2[1] - p1[1]
    cx, cy = p2[0] - p0[0], p2[1] - p0[1]
    la = math.hypot(ax, ay)
    lb = math.hypot(bx, by)
    lc = math.hypot(cx, cy)
    denom = la * lb * lc
    if denom < 1e-6:
        return 0.0
    cross = abs(ax * by - ay * bx)
    # 4 * area = 2 * |cross|, kappa = 4 * area / (la * lb * lc) = 2 * cross / denom
    return (2.0 * cross) / denom


@dataclass(frozen=True, slots=True)
class TrackMetrics:
    """Instantaneous geometric relationship between vehicle and active polyline."""

    cte_m: float
    alpha_rad: float
    curvature: float
    remaining_m: float
    off_route: bool
    arrived: bool
    lookahead_x: float
    lookahead_y: float
    progress_m: float
    lookahead_dist_m: float = 10.0
    road_z: float = 0.0
    fwd_lanes: int = 1
    is_highway: bool = False


@dataclass(frozen=True, slots=True)
class ControlCommand:
    """Continuous normalized steering and throttle commands in [-1, +1]."""

    u_steer: float
    u_throttle: float
    target_kmh: float
    reversing: bool = False
    handbrake: bool = False
    dodge_offset_m: float = 0.0


@dataclass(frozen=True, slots=True)
class LeadVehicleInfo:
    """Closest relevant NPC vehicle blocking the forward path or active lane."""

    detected: bool
    distance_m: float = 999.0
    speed_kmh: float = 0.0
    lateral_m: float = 0.0
    left_clear: bool = True
    right_clear: bool = True
    oncoming_clear: bool = True
    left_abeam: bool = False
    right_abeam: bool = False
    police_threat: bool = False
    police_evade_dir: int = 0
    police_boxed_in: bool = False


class RouteTracker:
    """Tracks progress along a 3D polyline and computes centerline error & lookahead."""

    def __init__(
        self,
        polyline: List[Point3D],
        seg_fwd_lanes: Optional[List[int]] = None,
        seg_is_highway: Optional[List[bool]] = None,
    ) -> None:
        if len(polyline) < 2:
            raise ValueError("RouteTracker requires a polyline with at least 2 points")
        self.polyline = list(polyline)
        self.seg_fwd_lanes: List[int] = (
            list(seg_fwd_lanes) if seg_fwd_lanes is not None else [1] * (len(self.polyline) - 1)
        )
        self.seg_is_highway: List[bool] = (
            list(seg_is_highway) if seg_is_highway is not None else [False] * (len(self.polyline) - 1)
        )
        self.arc = polyline_arc_lengths(self.polyline)
        self.total_length_m = self.arc[-1]
        self._seg_idx = 0

    def _project_segment(
        self, x: float, y: float, z: float, idx: int
    ) -> Tuple[float, float, float, float, float]:
        p0 = self.polyline[idx]
        p1 = self.polyline[idx + 1]
        vx = p1[0] - p0[0]
        vy = p1[1] - p0[1]
        seg_len_sq = vx * vx + vy * vy
        if seg_len_sq < 1e-9:
            t = 0.0
            px, py, pz = p0[0], p0[1], p0[2]
        else:
            t = clamp(((x - p0[0]) * vx + (y - p0[1]) * vy) / seg_len_sq, 0.0, 1.0)
            px = p0[0] + t * vx
            py = p0[1] + t * vy
            pz = p0[2] + t * (p1[2] - p0[2])
        dx = x - px
        dy = y - py
        dz = z - pz
        z_excess = max(0.0, abs(dz) - 4.0)
        cost = dx * dx + dy * dy + (4.0 * z_excess) ** 2
        return cost, t, px, py, pz

    def _point_at_arc(self, s: float) -> Tuple[float, float]:
        if s <= 0.0:
            return self.polyline[0][0], self.polyline[0][1]
        if s >= self.total_length_m:
            return self.polyline[-1][0], self.polyline[-1][1]
        # Binary search or scan from _seg_idx
        lo, hi = 0, len(self.arc) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self.arc[mid] <= s:
                lo = mid
            else:
                hi = mid
        seg_len = self.arc[lo + 1] - self.arc[lo]
        if seg_len < 1e-9:
            return self.polyline[lo][0], self.polyline[lo][1]
        frac = (s - self.arc[lo]) / seg_len
        p0, p1 = self.polyline[lo], self.polyline[lo + 1]
        return p0[0] + frac * (p1[0] - p0[0]), p0[1] + frac * (p1[1] - p0[1])

    def _upcoming_curvature(self, s_now: float, min_ahead_m: float = 8.0, max_ahead_m: float = 65.0) -> float:
        if self.total_length_m < 4.0:
            return 0.0
        chord_m = 12.0
        step_m = 5.0
        s_start = max(0.0, s_now)
        s_end = min(self.total_length_m, s_now + max_ahead_m)
        kappa_max = 0.0
        s = s_start
        while s <= s_end + 1e-6:
            s_prev = max(0.0, s - chord_m)
            s_next = min(self.total_length_m, s + chord_m)
            if (s - s_prev) >= 3.0 and (s_next - s) >= 3.0:
                x0, y0 = self._point_at_arc(s_prev)
                x1, y1 = self._point_at_arc(s)
                x2, y2 = self._point_at_arc(s_next)
                k = menger_curvature_2d((x0, y0, 0.0), (x1, y1, 0.0), (x2, y2, 0.0))
                if k > kappa_max:
                    kappa_max = k
            if s >= s_end:
                break
            s = min(s_end, s + step_m)
        return kappa_max

    def update(self, state: VehicleState, cfg: AutopilotConfig) -> TrackMetrics:
        n_segs = len(self.polyline) - 1
        win_lo = max(0, self._seg_idx - 3)
        win_hi = min(n_segs - 1, self._seg_idx + 25)

        best_idx = win_lo
        best_res = self._project_segment(state.x, state.y, state.z, win_lo)
        for idx in range(win_lo + 1, win_hi + 1):
            res = self._project_segment(state.x, state.y, state.z, idx)
            if res[0] < best_res[0]:
                best_res = res
                best_idx = idx

        # If local window distance exceeds reroute threshold, check full polyline once
        if best_res[0] > cfg.off_route_reroute_m ** 2:
            for idx in range(0, n_segs):
                res = self._project_segment(state.x, state.y, state.z, idx)
                if res[0] < best_res[0]:
                    best_res = res
                    best_idx = idx

        self._seg_idx = best_idx
        _cost, t, px, py, pz = best_res
        p0 = self.polyline[best_idx]
        p1 = self.polyline[best_idx + 1]
        seg_dx = p1[0] - p0[0]
        seg_dy = p1[1] - p0[1]
        seg_len = math.hypot(seg_dx, seg_dy)

        if seg_len > 1e-6:
            tx, ty = seg_dx / seg_len, seg_dy / seg_len
        else:
            tx, ty = math.cos(state.heading), math.sin(state.heading)

        # Signed cross-track error along left normal (-ty, tx):
        # >0 means car is to the LEFT of centerline -> needs RIGHT steer (u_steer < 0)
        cte_m = (state.x - px) * (-ty) + (state.y - py) * tx
        dist_2d = math.hypot(state.x - px, state.y - py)

        s_now = self.arc[best_idx] + t * (self.arc[best_idx + 1] - self.arc[best_idx])
        remaining_m = max(0.0, self.total_length_m - s_now)

        look_dist = clamp(
            cfg.lookahead_min_m + cfg.lookahead_speed_gain * state.speed_mps,
            cfg.lookahead_min_m,
            cfg.lookahead_max_m,
        )
        lx, ly = self._point_at_arc(min(self.total_length_m, s_now + look_dist))

        f_norm = math.hypot(state.fx, state.fy)
        if f_norm > 1e-6:
            fx, fy = state.fx / f_norm, state.fy / f_norm
        else:
            fx, fy = math.cos(state.heading), math.sin(state.heading)

        dx = lx - state.x
        dy = ly - state.y
        alpha_rad = math.atan2(fx * dy - fy * dx, fx * dx + fy * dy)
        curv_horizon_m = clamp(
            state.speed_mps * (2.4 if state.is_bike else 1.9) + 10.0,
            22.0,
            110.0 if state.is_bike else 95.0,
        )
        curvature = self._upcoming_curvature(s_now, max_ahead_m=curv_horizon_m)

        end_pt = self.polyline[-1]
        dist_to_goal = math.hypot(state.x - end_pt[0], state.y - end_pt[1])
        arrived = dist_to_goal <= cfg.waypoint_arrival_m

        return TrackMetrics(
            cte_m=cte_m,
            alpha_rad=alpha_rad,
            curvature=curvature,
            remaining_m=remaining_m,
            off_route=dist_2d > cfg.off_route_reroute_m,
            arrived=arrived,
            lookahead_x=lx,
            lookahead_y=ly,
            progress_m=s_now,
            lookahead_dist_m=look_dist,
            road_z=pz,
            fwd_lanes=self.seg_fwd_lanes[best_idx] if best_idx < len(self.seg_fwd_lanes) else 1,
            is_highway=self.seg_is_highway[best_idx] if best_idx < len(self.seg_is_highway) else False,
        )

    def project_ahead(self, x: float, y: float, z: float, s_car: float) -> Optional[Tuple[float, float]]:
        """Project a point onto the forward route window; returns (ds_ahead, dist_2d) or None."""
        n_segs = len(self.polyline) - 1
        win_lo = max(0, self._seg_idx)
        win_hi = min(n_segs - 1, self._seg_idx + 12)
        best_dist_sq = float("inf")
        best_s = -1.0
        for idx in range(win_lo, win_hi + 1):
            cost, t, px, py, _pz = self._project_segment(x, y, z, idx)
            d2 = (x - px) ** 2 + (y - py) ** 2
            if cost < best_dist_sq + 100.0 and d2 < best_dist_sq:
                best_dist_sq = d2
                best_s = self.arc[idx] + t * (self.arc[idx + 1] - self.arc[idx])
        if best_s < 0.0:
            return None
        ds = best_s - s_car
        if ds <= 0.0:
            return None
        return ds, math.sqrt(best_dist_sq)


def detect_lead_vehicle(
    state: VehicleState,
    npcs: List[NpcVehicle],
    tracker: Optional[RouteTracker],
    s_car: float = 0.0,
    max_range_m: float = 65.0,
    approaching_intersection: bool = False,
    wanted_level: int = 0,
    cops: Optional[List[NpcPed]] = None,
) -> LeadVehicleInfo:
    """Find closest blocking NPC vehicle and (when wanted > 0) police roadblocks/shooters."""
    if not state.in_vehicle or (not npcs and not cops):
        return LeadVehicleInfo(detected=False)

    f_norm = math.hypot(state.fx, state.fy)
    if f_norm > 1e-6:
        fx, fy = state.fx / f_norm, state.fy / f_norm
    else:
        fx, fy = math.cos(state.heading), math.sin(state.heading)

    best_dist = float("inf")
    best_speed = 0.0
    best_lat = 0.0
    left_clear = True
    right_clear = True
    oncoming_clear = True
    left_abeam = False
    right_abeam = False

    police_threat = False
    police_threat_dist = float("inf")
    police_threat_lat = 0.0

    side_fwd_m = clamp(state.speed_mps * 1.45, 28.0, 52.0)
    oncoming_fwd_m = max(65.0, state.speed_mps * 2.5)

    for npc in npcs:
        if abs(npc.z - state.z) > 4.5:
            continue
        dx = npc.x - state.x
        dy = npc.y - state.y
        lon = dx * fx + dy * fy
        # Right normal of (fx, fy) is (fy, -fx): +lat = right, -lat = left
        lat = dx * fy - dy * fx

        if -5.0 <= lon <= side_fwd_m:
            if -5.8 <= lat <= -1.8:
                left_clear = False
            elif 1.8 <= lat <= 5.8:
                right_clear = False

        if -6.0 <= lon <= 6.5:
            if -5.5 <= lat <= -1.6:
                left_abeam = True
            elif 1.6 <= lat <= 5.5:
                right_abeam = True

        nf_norm = math.hypot(npc.fx, npc.fy)
        nfx, nfy = (npc.fx / nf_norm, npc.fy / nf_norm) if nf_norm > 1e-6 else (fx, fy)
        npc_align = nfx * fx + nfy * fy

        if wanted_level > 0 and npc.is_police and 1.5 <= lon <= 26.0 and abs(lat) <= 4.2:
            is_blocking = (
                npc.speed_kmh < 22.0
                or abs(npc_align) < 0.55
                or (npc_align < -0.35 and abs(lat) < 3.5)
            )
            if is_blocking and lon < police_threat_dist:
                police_threat = True
                police_threat_dist = lon
                police_threat_lat = lat

        if npc_align < -0.3 and 0.0 <= lon <= oncoming_fwd_m and -7.5 <= lat <= -1.5:
            oncoming_clear = False
        # Ignore oncoming traffic in left lane
        if npc_align < -0.5 and lat < -1.2:
            continue

        corridor_half = 1.45 if state.is_bike else 2.1
        veh_len_sub = 3.0 if state.is_bike else 4.5
        cand_dist: Optional[float] = None
        if 2.0 < lon < 30.0 and abs(lat) < corridor_half:
            cand_dist = max(0.5, lon - veh_len_sub)

        if tracker is not None:
            proj = tracker.project_ahead(npc.x, npc.y, npc.z, s_car)
            if proj is not None:
                ds, dist_to_route = proj
                side_ok = (not state.is_bike) or (ds >= 14.0) or (lon > 1.0 and abs(lat) < 2.2)
                if 2.5 < ds < max_range_m and dist_to_route < corridor_half and side_ok:
                    rdist = max(0.5, ds - veh_len_sub)
                    if cand_dist is None or rdist < cand_dist:
                        cand_dist = rdist

        # Ignore faster same-direction cars pulling away unless very close
        if cand_dist is not None and npc_align > 0.5 and npc.speed_kmh > state.speed_kmh + 5.0 and cand_dist > 8.0:
            continue

        # Intersection cross-traffic yield: check perpendicular NPCs closing on our upcoming path
        cand_speed = npc.speed_kmh
        if (
            cand_dist is None
            and approaching_intersection
            and npc.speed_kmh > 8.0
            and 1.5 <= lon <= 22.0
            and 2.1 <= abs(lat) <= 14.0
            and abs(npc_align) < 0.65
        ):
            npc_lat_dir = nfx * fy - nfy * fx
            closing = (lat > 0.0 and npc_lat_dir < -0.25) or (lat < 0.0 and npc_lat_dir > 0.25)
            if closing:
                t_npc = abs(lat) / max(abs(npc_lat_dir) * npc.speed_mps, 1.0)
                t_us = lon / max(state.speed_mps, 3.0)
                if t_npc < 3.0 and abs(t_npc - t_us) < 2.2:
                    cand_dist = max(4.0, lon - 5.0)
                    cand_speed = 0.0

        if cand_dist is not None and cand_dist < best_dist:
            best_dist = cand_dist
            best_speed = cand_speed
            best_lat = lat

    if wanted_level > 0 and cops:
        for cop in cops:
            if abs(cop.z - state.z) > 4.5:
                continue
            dx = cop.x - state.x
            dy = cop.y - state.y
            lon = dx * fx + dy * fy
            lat = dx * fy - dy * fx
            if 1.5 <= lon <= 18.0 and abs(lat) <= 4.0 and lon < police_threat_dist:
                police_threat = True
                police_threat_dist = lon
                police_threat_lat = lat

    police_evade_dir = 0
    police_boxed_in = False
    if police_threat:
        if left_clear and right_clear:
            # Swerve away from threat's lateral offset (+lat = threat is right -> swerve left +1)
            police_evade_dir = 1 if police_threat_lat >= 0.0 else -1
        elif left_clear:
            police_evade_dir = 1
        elif right_clear:
            police_evade_dir = -1

        if police_threat_dist < 9.5 and state.speed_kmh < 14.0 and (
            (not left_clear and not right_clear) or police_threat_dist < 6.5
        ):
            police_boxed_in = True

    if best_dist < float("inf"):
        return LeadVehicleInfo(
            detected=True,
            distance_m=best_dist,
            speed_kmh=best_speed,
            lateral_m=best_lat,
            left_clear=left_clear,
            right_clear=right_clear,
            oncoming_clear=oncoming_clear,
            left_abeam=left_abeam,
            right_abeam=right_abeam,
            police_threat=police_threat,
            police_evade_dir=police_evade_dir,
            police_boxed_in=police_boxed_in,
        )
    return LeadVehicleInfo(
        detected=False,
        left_clear=left_clear,
        right_clear=right_clear,
        oncoming_clear=oncoming_clear,
        left_abeam=left_abeam,
        right_abeam=right_abeam,
        police_threat=police_threat,
        police_evade_dir=police_evade_dir,
        police_boxed_in=police_boxed_in,
    )


class StuckDetector:
    """Detects zero-progress stalls and commands timed reverse recovery."""

    def __init__(
        self,
        stuck_speed_kmh: float = 2.0,
        stuck_timeout_s: float = 2.5,
        stuck_reverse_s: float = 1.0,
    ) -> None:
        self.stuck_speed_kmh = stuck_speed_kmh
        self.stuck_timeout_s = stuck_timeout_s
        self.stuck_reverse_s = stuck_reverse_s
        self._stuck_elapsed = 0.0
        self._reverse_remaining = 0.0

    def reset(self) -> None:
        self._stuck_elapsed = 0.0
        self._reverse_remaining = 0.0

    def update(self, speed_kmh: float, commanding_throttle: bool, dt_s: float) -> bool:
        """Return True while reverse recovery should be active."""
        if dt_s <= 0.0:
            return self._reverse_remaining > 0.0

        if self._reverse_remaining > 0.0:
            self._reverse_remaining -= dt_s
            if self._reverse_remaining <= 0.0:
                self._reverse_remaining = 0.0
                self._stuck_elapsed = 0.0
                return False
            return True

        if commanding_throttle and speed_kmh < self.stuck_speed_kmh:
            self._stuck_elapsed += dt_s
            if self._stuck_elapsed >= self.stuck_timeout_s:
                self._reverse_remaining = self.stuck_reverse_s
                return True
        else:
            self._stuck_elapsed = 0.0
        return False


class CenterlineController:
    """Computes continuous steering, throttle, dodge, and handbrake drift commands."""

    def __init__(self, cfg: AutopilotConfig) -> None:
        self.cfg = cfg
        self.stuck = StuckDetector(
            stuck_speed_kmh=cfg.stuck_speed_kmh,
            stuck_timeout_s=cfg.stuck_timeout_s,
            stuck_reverse_s=cfg.stuck_reverse_s,
        )
        self._dodge_offset: float = 0.0
        self._hb_remaining_s: float = 0.0
        self._hb_cooldown_s: float = 0.0
        self._gas_latched: bool = False
        self._smooth_target_kmh: Optional[float] = None
        self._last_throttle_sign: int = 0
        self._switch_lockout_s: float = 0.0
        self._overtake_hold_s: float = 0.0
        self._police_rev_rem_s: float = 0.0
        self._police_rev_cd_s: float = 0.0
        self._police_rev_steer: float = 0.6
        self._bike_block_s: float = 0.0

    def reset(self) -> None:
        self.stuck.reset()
        self._dodge_offset = 0.0
        self._hb_remaining_s = 0.0
        self._hb_cooldown_s = 0.0
        self._gas_latched = False
        self._smooth_target_kmh = None
        self._last_throttle_sign = 0
        self._switch_lockout_s = 0.0
        self._overtake_hold_s = 0.0
        self._police_rev_rem_s = 0.0
        self._police_rev_cd_s = 0.0
        self._police_rev_steer = 0.6
        self._bike_block_s = 0.0

    def _update_handbrake(self, state: VehicleState, track: TrackMetrics, dt_s: float) -> bool:
        cfg = self.cfg
        if self._hb_cooldown_s > 0.0:
            self._hb_cooldown_s = max(0.0, self._hb_cooldown_s - dt_s)

        if not cfg.handbrake_drift_enabled or state.is_bike:
            self._hb_remaining_s = 0.0
            return False

        if self._hb_remaining_s > 0.0:
            if abs(state.yaw_rate) >= cfg.handbrake_max_yaw_rate or abs(track.alpha_rad) < 0.22:
                self._hb_remaining_s = 0.0
                self._hb_cooldown_s = cfg.handbrake_cooldown_s
                return False
            self._hb_remaining_s = max(0.0, self._hb_remaining_s - dt_s)
            if self._hb_remaining_s == 0.0:
                self._hb_cooldown_s = cfg.handbrake_cooldown_s
                return False
            return True

        if (
            self._hb_cooldown_s <= 0.0
            and state.speed_kmh >= cfg.handbrake_min_speed_kmh
            and abs(track.alpha_rad) >= cfg.handbrake_alpha_rad
            and abs(state.yaw_rate) < cfg.handbrake_max_yaw_rate
        ):
            self._hb_remaining_s = cfg.handbrake_pulse_s
            return True
        return False

    def compute(
        self,
        state: VehicleState,
        track: TrackMetrics,
        dt_s: float,
        slow_for_arrival: bool = True,
        lead: Optional[LeadVehicleInfo] = None,
    ) -> ControlCommand:
        cfg = self.cfg
        if self._police_rev_cd_s > 0.0:
            self._police_rev_cd_s = max(0.0, self._police_rev_cd_s - max(0.0, dt_s))

        if lead is not None and lead.police_threat and lead.police_boxed_in and self._police_rev_cd_s <= 0.0 and self._police_rev_rem_s <= 0.0:
            self._police_rev_rem_s = 0.75
            self._police_rev_cd_s = 2.8
            self._police_rev_steer = -0.75 if lead.police_evade_dir > 0 else 0.75

        if self._police_rev_rem_s > 0.0:
            self._police_rev_rem_s = max(0.0, self._police_rev_rem_s - max(0.0, dt_s))
            return ControlCommand(
                u_steer=self._police_rev_steer,
                u_throttle=-0.90,
                target_kmh=0.0,
                reversing=True,
                handbrake=False,
                dodge_offset_m=0.0,
            )

        # Target speed from upcoming road curvature + highway speed matching
        effective_cruise = cfg.highway_cruise_speed_kmh if track.is_highway else cfg.cruise_speed_kmh
        v_curve_mps = math.sqrt(cfg.max_lat_accel_mps2 / max(track.curvature, 1e-4))
        target_kmh = clamp(v_curve_mps * 3.6, cfg.min_corner_speed_kmh, effective_cruise)

        # Real-time heading-angle speed cap so car never demands top speed mid-turn
        abs_alpha = abs(track.alpha_rad)
        if state.is_bike:
            alpha_thresh = 0.30
            alpha_slope = 1.15
        else:
            alpha_thresh = 0.18 if effective_cruise >= 140.0 else 0.16
            alpha_slope = 2.4 if effective_cruise >= 140.0 else 3.2
        if abs_alpha > alpha_thresh:
            alpha_cap_kmh = clamp(
                effective_cruise / (1.0 + alpha_slope * (abs_alpha - alpha_thresh)),
                cfg.min_corner_speed_kmh,
                effective_cruise,
            )
            target_kmh = min(target_kmh, alpha_cap_kmh)

        # Smooth deceleration in final 35 m before destination
        if slow_for_arrival and track.remaining_m < 35.0:
            frac = clamp(track.remaining_m / 35.0, 0.0, 1.0)
            arr_kmh = cfg.min_corner_speed_kmh * (0.5 + 0.5 * frac)
            target_kmh = min(target_kmh, arr_kmh)

        # Telemetry-backed overtaking: TTC-scaled early trigger, bidirectional multi-lane pass,
        # abeam hold safety, and full-gas flow during overtake
        desired_dodge = 0.0
        overtake_active = False
        fresh_dodge = False
        police_evading = False
        if lead is not None and lead.police_threat and lead.police_evade_dir != 0:
            desired_dodge = float(lead.police_evade_dir) * 3.6
            overtake_active = True
            fresh_dodge = True
            police_evading = True
            self._overtake_hold_s = 1.0
        elif cfg.dodge_enabled and lead is not None and lead.detected:
            closing_mps = max(0.0, state.speed_mps - lead.speed_kmh / 3.6)
            dyn_trigger_m = clamp(
                max(cfg.dodge_trigger_dist_m, closing_mps * cfg.dodge_trigger_ttc_s + 8.0),
                cfg.dodge_trigger_dist_m,
                52.0,
            )
            if lead.distance_m < dyn_trigger_m:
                if track.fwd_lanes >= 2:
                    min_margin = 1.8 if state.is_bike else 2.4
                    hold_s = 0.45 if state.is_bike else 1.2
                    lead_cte_est = track.cte_m - lead.lateral_m
                    max_left_cte = 5.5 if track.fwd_lanes >= 3 else 4.2
                    min_right_cte = -3.5 if track.fwd_lanes >= 3 else (-2.6 if track.is_highway else -1.8)
                    cand_left: Optional[float] = None
                    if lead.left_clear and (lead_cte_est + cfg.dodge_lateral_offset_m) <= max_left_cte + 0.6:
                        cl = clamp(lead_cte_est + cfg.dodge_lateral_offset_m, 1.5, max_left_cte)
                        if (cl - lead_cte_est) >= min_margin:
                            cand_left = cl
                    cand_right: Optional[float] = None
                    if lead.right_clear and (lead_cte_est - cfg.dodge_lateral_offset_m) >= min_right_cte - 0.6:
                        cr = clamp(lead_cte_est - cfg.dodge_lateral_offset_m, min_right_cte, max_left_cte - 1.5)
                        if (lead_cte_est - cr) >= min_margin:
                            cand_right = cr
                    if cand_left is not None and cand_right is not None:
                        in_left_lane = (track.cte_m > 1.2) or (self._dodge_offset > 1.0)
                        if (in_left_lane and (lead_cte_est - cand_right) >= 2.6) or (lead.lateral_m < -0.5):
                            desired_dodge = cand_right
                        else:
                            desired_dodge = cand_left
                        overtake_active = True
                        fresh_dodge = True
                        self._overtake_hold_s = hold_s
                    elif cand_left is not None:
                        desired_dodge = cand_left
                        overtake_active = True
                        fresh_dodge = True
                        self._overtake_hold_s = hold_s
                    elif cand_right is not None:
                        desired_dodge = cand_right
                        overtake_active = True
                        fresh_dodge = True
                        self._overtake_hold_s = hold_s
                elif (
                    cfg.twoway_overtake_enabled
                    and track.fwd_lanes == 1
                    and track.curvature < (0.025 if state.is_bike else 0.015)
                    and lead.left_clear
                    and lead.oncoming_clear
                    and lead.speed_kmh < cfg.twoway_overtake_max_lead_kmh
                ):
                    desired_dodge = cfg.twoway_overtake_offset_m
                    overtake_active = True
                    fresh_dodge = True
                    self._overtake_hold_s = 1.2
                elif (
                    state.is_bike
                    and lead.right_clear
                    and track.curvature < 0.025
                    and lead.speed_kmh < 35.0
                ):
                    desired_dodge = -1.7
                    overtake_active = True
                    fresh_dodge = True
                    self._overtake_hold_s = 0.45

        if not overtake_active:
            if track.fwd_lanes == 1 and lead is not None and not lead.oncoming_clear:
                self._overtake_hold_s = 0.0
            else:
                if lead is not None and (
                    (self._dodge_offset > 0.5 and lead.right_abeam)
                    or (self._dodge_offset < -0.5 and lead.left_abeam)
                ):
                    self._overtake_hold_s = max(self._overtake_hold_s, 0.45)
                if self._overtake_hold_s > 0.0:
                    self._overtake_hold_s = max(0.0, self._overtake_hold_s - max(0.0, dt_s))
                    desired_dodge = self._dodge_offset
                    overtake_active = True
                    if lead is not None and lead.detected and abs(lead.lateral_m) < 1.8:
                        fresh_dodge = False

        if overtake_active:
            step = 20.0 * max(0.0, dt_s)
            diff = desired_dodge - self._dodge_offset
            self._dodge_offset += clamp(diff, -step, step)
        else:
            decay = (10.5 if state.is_bike else 4.5) * max(0.0, dt_s)
            if self._dodge_offset > 0.0:
                self._dodge_offset = max(0.0, self._dodge_offset - decay)
            elif self._dodge_offset < 0.0:
                self._dodge_offset = min(0.0, self._dodge_offset + decay)

        effective_cte = track.cte_m - self._dodge_offset
        dodge_alpha = math.atan2(self._dodge_offset, max(track.lookahead_dist_m, 6.0))

        # Steering law: Pure Pursuit geometric curvature + Stanley CTE (with dodge offset) + yaw damping
        # +u_steer -> LEFT (A), -u_steer -> RIGHT (D)
        pp_steer = math.atan2(
            2.0 * 2.6 * math.sin(track.alpha_rad),
            max(track.lookahead_dist_m, 4.0),
        ) / 0.55
        raw_steer = (
            cfg.k_heading * (pp_steer + 0.58 * dodge_alpha)
            - cfg.k_cte * math.atan2(effective_cte, max(state.speed_mps, 2.0))
            - cfg.k_yaw_damp * state.yaw_rate
        )
        u_steer = clamp(raw_steer / (1.0 + cfg.speed_steer_damp * state.speed_mps), -1.0, 1.0)

        # Adaptive cruise / emergency braking when dodge is impossible or gap is critical
        emergency_brake = False
        dodging = fresh_dodge
        if lead is not None and lead.detected:
            safe_gap = cfg.follow_min_gap_m + cfg.follow_time_headway_s * state.speed_mps
            acc_pad_m = 10.0 if state.is_bike else 18.0
            if police_evading:
                if lead.distance_m <= 4.5 and abs(lead.lateral_m) < 1.3:
                    target_kmh = 0.0
                    emergency_brake = True
            elif dodging:
                emg_dodge_gap = cfg.follow_emergency_gap_m + 0.14 * state.speed_mps
                if lead.distance_m <= emg_dodge_gap and abs(lead.lateral_m) < 1.6:
                    target_kmh = 0.0
                    emergency_brake = True
            elif lead.distance_m <= cfg.follow_emergency_gap_m:
                target_kmh = 0.0
                emergency_brake = True
            elif lead.distance_m < safe_gap + acc_pad_m:
                if lead.distance_m < safe_gap:
                    ratio = clamp(
                        (lead.distance_m - cfg.follow_emergency_gap_m)
                        / max(1.0, safe_gap - cfg.follow_emergency_gap_m),
                        0.0,
                        1.0,
                    )
                    acc_kmh = lead.speed_kmh * ratio
                else:
                    acc_kmh = lead.speed_kmh + (lead.distance_m - safe_gap) * 2.5
                target_kmh = min(target_kmh, acc_kmh)

        bike_stopped_blocked = bool(
            state.is_bike
            and lead is not None
            and lead.detected
            and state.speed_kmh < 3.0
            and (emergency_brake or lead.distance_m <= cfg.follow_emergency_gap_m + 1.5)
        )
        if bike_stopped_blocked:
            self._bike_block_s += max(0.0, dt_s)
        else:
            self._bike_block_s = 0.0

        if state.is_bike and self._bike_block_s >= 1.2 and lead is not None and lead.detected:
            if lead.left_clear or lead.right_clear:
                escape_dir = -1.0 if lead.right_clear else 1.0
                self._dodge_offset = escape_dir * 2.0
                self._overtake_hold_s = 0.65
                emergency_brake = False
                target_kmh = max(target_kmh, 35.0)

        # Snap target speed down immediately on traffic/emergency; smooth upward jumps to avoid chatter
        if emergency_brake or self._smooth_target_kmh is None:
            self._smooth_target_kmh = target_kmh
        elif target_kmh < self._smooth_target_kmh and lead is not None and lead.detected:
            self._smooth_target_kmh = target_kmh
        else:
            up_gain = 0.55 if cfg.cruise_speed_kmh >= 140.0 else 0.25
            self._smooth_target_kmh = up_gain * target_kmh + (1.0 - up_gain) * self._smooth_target_kmh
        target_kmh = self._smooth_target_kmh

        # Schmitt-trigger W latch + coast-first deceleration + W<->S switch lockout + No-Reverse Guard
        if self._switch_lockout_s > 0.0:
            self._switch_lockout_s = max(0.0, self._switch_lockout_s - max(0.0, dt_s))

        speed_kmh = state.speed_kmh
        if emergency_brake:
            self._gas_latched = False
            u_throttle = -1.0
        elif speed_kmh > target_kmh + cfg.speed_hysteresis_high_kmh:
            self._gas_latched = False
            over = speed_kmh - (target_kmh + cfg.speed_hysteresis_high_kmh)
            u_throttle = -clamp(0.35 + over / 22.0, 0.35, 1.0)
        elif speed_kmh < target_kmh - cfg.speed_hysteresis_low_kmh:
            self._gas_latched = True
            u_throttle = 1.0
        elif self._gas_latched and speed_kmh < target_kmh + 1.5:
            u_throttle = 1.0
        else:
            self._gas_latched = False
            u_throttle = 0.0

        # Never hold S once nearly stopped during forward braking (prevents accidental reverse!)
        if u_throttle < 0.0 and state.forward_speed_mps < 0.8:
            u_throttle = 0.0

        want_sign = 1 if u_throttle > 0.05 else (-1 if u_throttle < -0.05 else 0)
        if (not emergency_brake) and cfg.throttle_switch_cooldown_s > 0.0:
            launching_from_stop = (want_sign == 1 and speed_kmh < 15.0)
            if launching_from_stop:
                self._switch_lockout_s = 0.0
            elif (
                want_sign != 0
                and self._last_throttle_sign != 0
                and want_sign != self._last_throttle_sign
            ):
                self._switch_lockout_s = cfg.throttle_switch_cooldown_s
                self._last_throttle_sign = 0
                u_throttle = 0.0
                self._gas_latched = False
                want_sign = 0
            elif self._switch_lockout_s > 0.0 and want_sign != 0:
                u_throttle = 0.0
                self._gas_latched = False
                want_sign = 0
        if want_sign != 0:
            self._last_throttle_sign = want_sign

        handbrake = self._update_handbrake(state, track, dt_s)
        if handbrake and u_throttle > 0.0:
            u_throttle = 0.0
            self._gas_latched = False

        liftoff_speed = max(cfg.min_corner_speed_kmh + 18.0, 62.0) if cfg.cruise_speed_kmh >= 140.0 else max(cfg.min_corner_speed_kmh + 16.0, 46.0)
        liftoff_steer = 0.72 if cfg.cruise_speed_kmh >= 140.0 else 0.45
        if (
            (not state.is_bike)
            and (not overtake_active)
            and (not emergency_brake)
            and u_throttle > 0.0
            and speed_kmh > liftoff_speed
            and (abs(u_steer) >= liftoff_steer or abs(track.alpha_rad) >= 0.30)
        ):
            u_throttle = 0.0
            self._gas_latched = False

        if speed_kmh < 1.5 and abs(u_throttle) < 0.05:
            u_steer = 0.0

        blocked_by_traffic = bool(
            lead is not None
            and lead.detected
            and lead.distance_m < 10.0
            and lead.speed_kmh < 8.0
            and not (state.is_bike and self._bike_block_s >= 2.2)
        )
        stuck_cmd_active = (u_throttle > 0.2) or (state.is_bike and self._bike_block_s >= 2.2)
        reversing = self.stuck.update(speed_kmh, stuck_cmd_active and (not blocked_by_traffic), dt_s)
        if reversing:
            self._hb_remaining_s = 0.0
            rev_steer = -0.6 if track.alpha_rad >= 0.0 else 0.6
            return ControlCommand(
                u_steer=rev_steer,
                u_throttle=-0.85,
                target_kmh=0.0,
                reversing=True,
                handbrake=False,
                dodge_offset_m=0.0,
            )

        return ControlCommand(
            u_steer=u_steer,
            u_throttle=u_throttle,
            target_kmh=target_kmh,
            reversing=False,
            handbrake=handbrake,
            dodge_offset_m=self._dodge_offset,
        )

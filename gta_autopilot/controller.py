"""Route tracking, curvature speed planning, centerline steering, and stuck recovery."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.memory import NpcVehicle, VehicleState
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


@dataclass(frozen=True, slots=True)
class ControlCommand:
    """Continuous normalized steering and throttle commands in [-1, +1]."""

    u_steer: float
    u_throttle: float
    target_kmh: float
    reversing: bool = False


@dataclass(frozen=True, slots=True)
class LeadVehicleInfo:
    """Closest relevant NPC vehicle blocking the forward path or active lane."""

    detected: bool
    distance_m: float = 999.0
    speed_kmh: float = 0.0


class RouteTracker:
    """Tracks progress along a 3D polyline and computes centerline error & lookahead."""

    def __init__(self, polyline: List[Point3D]) -> None:
        if len(polyline) < 2:
            raise ValueError("RouteTracker requires a polyline with at least 2 points")
        self.polyline = list(polyline)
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
        kappa_max = 0.0
        n = len(self.polyline)
        for i in range(1, n - 1):
            ds = self.arc[i] - s_now
            if ds < -5.0:
                continue
            if ds > max_ahead_m:
                break
            seg_a = self.arc[i] - self.arc[i - 1]
            seg_b = self.arc[i + 1] - self.arc[i]
            if seg_a >= 2.0 and seg_b >= 2.0 and (ds >= min_ahead_m or ds >= 0.0):
                p0, p1, p2 = self.polyline[i - 1], self.polyline[i], self.polyline[i + 1]
                k_menger = menger_curvature_2d(p0, p1, p2)
                # Account for sharp intersections between long straight road segments
                ux1, uy1 = (p1[0] - p0[0]) / seg_a, (p1[1] - p0[1]) / seg_a
                ux2, uy2 = (p2[0] - p1[0]) / seg_b, (p2[1] - p1[1]) / seg_b
                dot = clamp(ux1 * ux2 + uy1 * uy2, -1.0, 1.0)
                half_sin = math.sqrt(max(0.0, (1.0 - dot) * 0.5))
                k_turn = (2.0 * half_sin) / min(seg_a, seg_b, 18.0)
                k = max(k_menger, k_turn)
                if k > kappa_max:
                    kappa_max = k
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
        curvature = self._upcoming_curvature(s_now)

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
) -> LeadVehicleInfo:
    """Find the closest NPC vehicle directly ahead in our forward corridor or active lane."""
    if not state.in_vehicle or not npcs:
        return LeadVehicleInfo(detected=False)

    f_norm = math.hypot(state.fx, state.fy)
    if f_norm > 1e-6:
        fx, fy = state.fx / f_norm, state.fy / f_norm
    else:
        fx, fy = math.cos(state.heading), math.sin(state.heading)

    best_dist = float("inf")
    best_speed = 0.0

    for npc in npcs:
        if abs(npc.z - state.z) > 4.5:
            continue
        dx = npc.x - state.x
        dy = npc.y - state.y
        lon = dx * fx + dy * fy
        lat = abs(-dx * fy + dy * fx)

        cand_dist: Optional[float] = None
        if 2.5 < lon < 32.0 and lat < 2.6:
            cand_dist = max(0.5, lon - 4.5)

        if tracker is not None:
            proj = tracker.project_ahead(npc.x, npc.y, npc.z, s_car)
            if proj is not None:
                ds, dist_to_route = proj
                if 2.5 < ds < max_range_m and dist_to_route < 2.8:
                    rdist = max(0.5, ds - 4.5)
                    if cand_dist is None or rdist < cand_dist:
                        cand_dist = rdist

        if cand_dist is not None and cand_dist < best_dist:
            best_dist = cand_dist
            best_speed = npc.speed_kmh

    if best_dist < float("inf"):
        return LeadVehicleInfo(detected=True, distance_m=best_dist, speed_kmh=best_speed)
    return LeadVehicleInfo(detected=False)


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
    """Computes continuous steering & throttle commands for centerline tracking."""

    def __init__(self, cfg: AutopilotConfig) -> None:
        self.cfg = cfg
        self.stuck = StuckDetector(
            stuck_speed_kmh=cfg.stuck_speed_kmh,
            stuck_timeout_s=cfg.stuck_timeout_s,
            stuck_reverse_s=cfg.stuck_reverse_s,
        )

    def reset(self) -> None:
        self.stuck.reset()

    def compute(
        self,
        state: VehicleState,
        track: TrackMetrics,
        dt_s: float,
        slow_for_arrival: bool = True,
        lead: Optional[LeadVehicleInfo] = None,
    ) -> ControlCommand:
        cfg = self.cfg

        # Target speed from upcoming road curvature
        v_curve_mps = math.sqrt(cfg.max_lat_accel_mps2 / max(track.curvature, 1e-4))
        target_kmh = clamp(v_curve_mps * 3.6, cfg.min_corner_speed_kmh, cfg.cruise_speed_kmh)

        # Smooth deceleration in final 35 m before destination
        if slow_for_arrival and track.remaining_m < 35.0:
            frac = clamp(track.remaining_m / 35.0, 0.0, 1.0)
            arr_kmh = cfg.min_corner_speed_kmh * (0.5 + 0.5 * frac)
            target_kmh = min(target_kmh, arr_kmh)

        # Steering law: Pure Pursuit geometric curvature + Stanley CTE + yaw damping
        # +u_steer -> LEFT (A), -u_steer -> RIGHT (D)
        pp_steer = math.atan2(
            2.0 * 2.6 * math.sin(track.alpha_rad),
            max(track.lookahead_dist_m, 4.0),
        ) / 0.55
        raw_steer = (
            cfg.k_heading * pp_steer
            - cfg.k_cte * math.atan2(track.cte_m, max(state.speed_mps, 2.0))
            - cfg.k_yaw_damp * state.yaw_rate
        )
        u_steer = clamp(raw_steer / (1.0 + cfg.speed_steer_damp * state.speed_mps), -1.0, 1.0)

        # Adaptive cruise / lead-vehicle braking
        emergency_brake = False
        if lead is not None and lead.detected:
            safe_gap = cfg.follow_min_gap_m + cfg.follow_time_headway_s * state.speed_mps
            if lead.distance_m <= cfg.follow_emergency_gap_m:
                target_kmh = 0.0
                emergency_brake = True
            elif lead.distance_m < safe_gap + 18.0:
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

        # Throttle / brake with hysteresis deadband and crisp acceleration
        speed_kmh = state.speed_kmh
        if emergency_brake:
            u_throttle = -1.0
        elif speed_kmh < target_kmh - cfg.speed_hysteresis_low_kmh:
            err = target_kmh - speed_kmh
            if err >= 8.0:
                u_throttle = 1.0
            else:
                u_throttle = clamp(0.45 + (err / 8.0) * 0.55, 0.45, 1.0)
        elif speed_kmh > target_kmh + cfg.speed_hysteresis_high_kmh:
            over = speed_kmh - target_kmh
            u_throttle = -clamp(over / 16.0, 0.30, 1.0)
        else:
            u_throttle = 0.0

        reversing = self.stuck.update(speed_kmh, u_throttle > 0.2, dt_s)
        if reversing:
            rev_steer = -0.6 if track.alpha_rad >= 0.0 else 0.6
            return ControlCommand(
                u_steer=rev_steer,
                u_throttle=-0.85,
                target_kmh=0.0,
                reversing=True,
            )

        return ControlCommand(
            u_steer=u_steer,
            u_throttle=u_throttle,
            target_kmh=target_kmh,
            reversing=False,
        )

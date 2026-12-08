"""3D Helicopter & Airplane autopilot with terrain/obstacle clearance and no-fly avoidance."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Tuple

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.memory import VehicleState


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True, slots=True)
class NoFlyZone:
    """Circular restricted airspace (SAM sites / military bases)."""

    name: str
    cx: float
    cy: float
    radius_m: float


@dataclass(frozen=True, slots=True)
class ObstacleZone:
    """Known tall terrain peak, skyscraper, tower, or bridge span."""

    name: str
    cx: float
    cy: float
    radius_m: float
    top_z_m: float


# Verified against GTA San Andreas info.zon (REST, EASB1) plus SAM engagement buffer.
NO_FLY_ZONES: Tuple[NoFlyZone, ...] = (
    NoFlyZone("AREA_69", cx=165.0, cy=1890.0, radius_m=480.0),
    NoFlyZone("EASTER_BASIN", cx=-1410.0, cy=440.0, radius_m=380.0),
)

# Major tall terrain and skyline obstacles across San Andreas.
OBSTACLE_ZONES: Tuple[ObstacleZone, ...] = (
    ObstacleZone("MT_CHILIAD", cx=-2320.0, cy=-1620.0, radius_m=680.0, top_z_m=520.0),
    ObstacleZone("LS_MAZE_BANK", cx=1544.0, cy=-1353.0, radius_m=360.0, top_z_m=340.0),
    ObstacleZone("LS_COMMERCE", cx=1460.0, cy=-1580.0, radius_m=280.0, top_z_m=190.0),
    ObstacleZone("SF_DOWNTOWN", cx=-1755.0, cy=885.0, radius_m=420.0, top_z_m=270.0),
    ObstacleZone("SF_MISSIONARY", cx=-2520.0, cy=-620.0, radius_m=240.0, top_z_m=240.0),
    ObstacleZone("GANT_BRIDGE", cx=-2680.0, cy=1800.0, radius_m=380.0, top_z_m=175.0),
    ObstacleZone("GARVER_BRIDGE", cx=-1180.0, cy=870.0, radius_m=320.0, top_z_m=120.0),
    ObstacleZone("LV_STRIP", cx=2100.0, cy=1680.0, radius_m=620.0, top_z_m=160.0),
    ObstacleZone("BONE_BIG_EAR", cx=-310.0, cy=1540.0, radius_m=320.0, top_z_m=155.0),
    ObstacleZone("VINEWOOD_HILLS", cx=1150.0, cy=-820.0, radius_m=520.0, top_z_m=145.0),
    ObstacleZone("BAYSIDE_HILLS", cx=-2150.0, cy=2100.0, radius_m=420.0, top_z_m=125.0),
    ObstacleZone("SHERMAN_DAM", cx=-720.0, cy=2020.0, radius_m=340.0, top_z_m=115.0),
    ObstacleZone("NORTH_ROCK", cx=2420.0, cy=-520.0, radius_m=380.0, top_z_m=140.0),
)

# 12-point scenic San Andreas perimeter loop strictly outside all no-fly zones and world edges.
AIR_CRUISE_LOOP: Tuple[Tuple[float, float], ...] = (
    (650.0, -2050.0),     # 0: LS Airport / Beach South
    (2250.0, -2100.0),    # 1: LS Docks East
    (2520.0, -450.0),     # 2: Palomino / North Rock Coast
    (2520.0, 1250.0),     # 3: LV East
    (2200.0, 2480.0),     # 4: LV North / Prickle Pine
    (150.0, 2560.0),      # 5: North of Area 69 (safe margin > 670 m)
    (-1400.0, 2520.0),    # 6: El Quebrados / Bayside North
    (-2520.0, 2250.0),    # 7: Bayside West / Gant Approach
    (-2540.0, 950.0),     # 8: SF West Coast (well west of Easter Basin)
    (-2540.0, -450.0),    # 9: SF South Coast
    (-2520.0, -1950.0),   # 10: Angel Pine / Chiliad Southwest
    (-1100.0, -2150.0),   # 11: Flint / LS West Coast
)


class TerrainGrid:
    """Fast O(1) 2D spatial grid storing maximum known road elevation per cell."""

    def __init__(self, cell_size_m: float = 150.0) -> None:
        self.cell_size_m = float(cell_size_m)
        self._cells: Dict[Tuple[int, int], float] = {}

    def add_point(self, x: float, y: float, z: float) -> None:
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return
        cx = int(math.floor(x / self.cell_size_m))
        cy = int(math.floor(y / self.cell_size_m))
        prev = self._cells.get((cx, cy))
        if prev is None or z > prev:
            self._cells[(cx, cy)] = z

    @classmethod
    def from_road_graph(cls, graph: object, cell_size_m: float = 150.0) -> TerrainGrid:
        grid = cls(cell_size_m=cell_size_m)
        nodes = getattr(graph, "nodes", None)
        if nodes is not None:
            for node in nodes.values():
                grid.add_point(node.x, node.y, node.z)
        return grid

    @classmethod
    def from_points(
        cls, points: Iterable[Tuple[float, float, float]], cell_size_m: float = 150.0
    ) -> TerrainGrid:
        grid = cls(cell_size_m=cell_size_m)
        for x, y, z in points:
            grid.add_point(x, y, z)
        return grid

    def max_elevation_near(self, x: float, y: float, radius_cells: int = 1) -> float:
        cx = int(math.floor(x / self.cell_size_m))
        cy = int(math.floor(y / self.cell_size_m))
        max_z = 0.0
        for dx in range(-radius_cells, radius_cells + 1):
            for dy in range(-radius_cells, radius_cells + 1):
                val = self._cells.get((cx + dx, cy + dy))
                if val is not None and val > max_z:
                    max_z = val
        return max_z


def _segment_circle_distance_sq(
    ax: float, ay: float, bx: float, by: float, cx: float, cy: float
) -> Tuple[float, float]:
    """Return (min_dist_sq_to_center, t_closest) for segment A->B and center C."""
    vx = bx - ax
    vy = by - ay
    seg_sq = vx * vx + vy * vy
    if seg_sq < 1e-9:
        dx = cx - ax
        dy = cy - ay
        return dx * dx + dy * dy, 0.0
    t = clamp(((cx - ax) * vx + (cy - ay) * vy) / seg_sq, 0.0, 1.0)
    px = ax + t * vx
    py = ay + t * vy
    dx = cx - px
    dy = cy - py
    return dx * dx + dy * dy, t


def resolve_restricted_target(
    x: float,
    y: float,
    gx: float,
    gy: float,
    margin_m: float = 140.0,
    prev_side: int = 0,
    zones: Tuple[NoFlyZone, ...] = NO_FLY_ZONES,
) -> Tuple[float, float, bool, int, str]:
    """Compute a safe navigation point avoiding all no-fly zones.

    Returns (target_x, target_y, detour_active, chosen_side, zone_warning).
    """
    best_escape_zone: Optional[NoFlyZone] = None
    best_escape_d = float("inf")
    for z in zones:
        safe_r = z.radius_m + margin_m
        d = math.hypot(x - z.cx, y - z.cy)
        if d < safe_r and d < best_escape_d:
            best_escape_d = d
            best_escape_zone = z

    if best_escape_zone is not None:
        z = best_escape_zone
        safe_r = z.radius_m + margin_m
        dx = x - z.cx
        dy = y - z.cy
        d = math.hypot(dx, dy)
        if d < 1e-3:
            ang = math.atan2(y - gy, x - gx)
            ux, uy = math.cos(ang), math.sin(ang)
        else:
            ux, uy = dx / d, dy / d
        # Deep inside zone: pure radial escape. Near perimeter: blend radial push + tangent arc.
        if d < safe_r - 45.0:
            esc_r = safe_r + 150.0
            return z.cx + esc_r * ux, z.cy + esc_r * uy, True, prev_side, z.name
        a_start = math.atan2(dy, dx)
        a_goal = math.atan2(gy - z.cy, gx - z.cx)
        delta = wrap_angle(a_goal - a_start)
        side = prev_side if (prev_side in (-1, 1) and abs(abs(delta) - math.pi) < 0.55) else (1 if delta >= 0.0 else -1)
        a_wp = a_start + side * math.radians(28.0)
        esc_r = safe_r + 135.0
        return z.cx + esc_r * math.cos(a_wp), z.cy + esc_r * math.sin(a_wp), True, side, z.name

    # Clamp goal if the destination itself lies inside a restricted zone.
    goal_warning = ""
    tx, ty = gx, gy
    for z in zones:
        safe_r = z.radius_m + margin_m
        gdx = tx - z.cx
        gdy = ty - z.cy
        gd = math.hypot(gdx, gdy)
        if gd < safe_r:
            goal_warning = z.name
            clamp_r = safe_r + 100.0
            if gd < 1e-3:
                ang = math.atan2(y - z.cy, x - z.cx)
                tx = z.cx + clamp_r * math.cos(ang)
                ty = z.cy + clamp_r * math.sin(ang)
            else:
                tx = z.cx + clamp_r * (gdx / gd)
                ty = z.cy + clamp_r * (gdy / gd)

    # Check if the straight flight line intersects any restricted zone.
    blocking_zone: Optional[NoFlyZone] = None
    best_t = 2.0
    for z in zones:
        safe_r = z.radius_m + margin_m
        dist_sq, t = _segment_circle_distance_sq(x, y, tx, ty, z.cx, z.cy)
        if dist_sq < safe_r * safe_r and t < best_t:
            best_t = t
            blocking_zone = z

    if blocking_zone is None:
        return tx, ty, bool(goal_warning), 0, goal_warning

    z = blocking_zone
    safe_r = z.radius_m + margin_m
    detour_r = safe_r + 125.0
    a_start = math.atan2(y - z.cy, x - z.cx)
    a_goal = math.atan2(ty - z.cy, tx - z.cx)
    delta = wrap_angle(a_goal - a_start)

    if prev_side in (-1, 1) and abs(abs(delta) - math.pi) < 0.55:
        side = prev_side
    else:
        side = 1 if delta >= 0.0 else -1

    # Arc around the zone perimeter at detour_r using small chords so we never clip safe_r.
    arc_span = delta if (side * delta) > 0.0 else delta + side * (2.0 * math.pi)
    step_ang = clamp(abs(arc_span), math.radians(26.0), math.radians(40.0))
    a_wp = a_start + side * step_ang
    wx = z.cx + detour_r * math.cos(a_wp)
    wy = z.cy + detour_r * math.sin(a_wp)
    return wx, wy, True, side, z.name


def compute_safe_altitude(
    x: float,
    y: float,
    heading: float,
    speed_mps: float,
    min_alt_m: float,
    terrain_clearance_m: float,
    obstacle_clearance_m: float,
    terrain_grid: Optional[TerrainGrid] = None,
    is_plane: bool = False,
    obstacles: Tuple[ObstacleZone, ...] = OBSTACLE_ZONES,
) -> float:
    """Sample forward flight corridor for minimum safe MSL altitude."""
    safe_alt = min_alt_m
    horizon_m = max(260.0, speed_mps * 5.5) if is_plane else max(150.0, speed_mps * 4.2)
    hx, hy = math.cos(heading), math.sin(heading)
    rx, ry = -hy, hx

    sample_fracs = (0.0, 0.25, 0.5, 0.75, 1.0)
    lateral_offsets = (0.0, -50.0, 50.0) if is_plane else (0.0, -35.0, 35.0)
    if terrain_grid is not None:
        for frac in sample_fracs:
            dist = frac * horizon_m
            for lat in lateral_offsets:
                sx = x + hx * dist + rx * lat
                sy = y + hy * dist + ry * lat
                ground_z = terrain_grid.max_elevation_near(sx, sy, radius_cells=1)
                safe_alt = max(safe_alt, ground_z + terrain_clearance_m)

    ex = x + hx * horizon_m
    ey = y + hy * horizon_m
    corridor_pad = 95.0 if is_plane else 75.0
    for obs in obstacles:
        dist_sq, _ = _segment_circle_distance_sq(x, y, ex, ey, obs.cx, obs.cy)
        limit = obs.radius_m + corridor_pad
        if dist_sq <= limit * limit:
            safe_alt = max(safe_alt, obs.top_z_m + obstacle_clearance_m)

    return safe_alt


@dataclass(frozen=True, slots=True)
class FlightCommand:
    """Normalized 4-axis flight command for PWM actuation and HUD display."""

    u_throttle: float
    u_pitch: float
    u_roll: float
    u_yaw: float
    target_kmh: float
    target_alt_m: float
    remaining_m: float
    mode: str
    zone_warning: str = ""


class FlightAutopilot:
    """Closed-loop 3D guidance and flight control for Helicopters and Airplanes."""

    def __init__(
        self,
        cfg: AutopilotConfig,
        terrain_grid: Optional[TerrainGrid] = None,
    ) -> None:
        self.cfg = cfg
        self.terrain_grid = terrain_grid
        self._detour_side = 0
        self._cruise_idx: Optional[int] = None
        self._orbit_dir = 1

    def reset(self) -> None:
        self._detour_side = 0
        self._cruise_idx = None

    def _select_cruise_target(self, state: VehicleState) -> Tuple[float, float]:
        if self._cruise_idx is None:
            # Pick the nearest forward tour point so we join the loop smoothly.
            best_idx = 0
            best_score = float("inf")
            hx, hy = math.cos(state.heading), math.sin(state.heading)
            for idx, (wx, wy) in enumerate(AIR_CRUISE_LOOP):
                dx, dy = wx - state.x, wy - state.y
                d = math.hypot(dx, dy)
                if d < 120.0:
                    continue
                dot = (dx * hx + dy * hy) / max(d, 1e-6)
                score = d - 450.0 * dot
                if score < best_score:
                    best_score = score
                    best_idx = idx
            self._cruise_idx = best_idx

        wp_x, wp_y = AIR_CRUISE_LOOP[self._cruise_idx]
        arrive_r = 280.0 if state.is_plane else 170.0
        if math.hypot(wp_x - state.x, wp_y - state.y) <= arrive_r:
            self._cruise_idx = (self._cruise_idx + 1) % len(AIR_CRUISE_LOOP)
            wp_x, wp_y = AIR_CRUISE_LOOP[self._cruise_idx]
        return wp_x, wp_y

    def _apply_obstacle_steering_bias(
        self,
        state: VehicleState,
        desired_heading: float,
        clearance_m: float,
    ) -> float:
        """Bias heading laterally if a very tall peak ahead sits above current altitude."""
        lookahead = 520.0 if state.is_plane else 320.0
        hx, hy = math.cos(desired_heading), math.sin(desired_heading)
        ex = state.x + hx * lookahead
        ey = state.y + hy * lookahead

        for obs in OBSTACLE_ZONES:
            if state.z >= obs.top_z_m + clearance_m - 15.0:
                continue
            pad = obs.radius_m + (75.0 if state.is_plane else 55.0)
            dist_sq, t = _segment_circle_distance_sq(state.x, state.y, ex, ey, obs.cx, obs.cy)
            if dist_sq < pad * pad and t > 0.02:
                ang_to_obs = math.atan2(obs.cy - state.y, obs.cx - state.x)
                rel = wrap_angle(ang_to_obs - desired_heading)
                turn_dir = -1.0 if rel >= 0.0 else 1.0
                strength = clamp(1.0 - math.sqrt(dist_sq) / pad, 0.25, 1.0)
                return wrap_angle(desired_heading + turn_dir * 0.55 * strength)
        return desired_heading

    def compute(
        self,
        state: VehicleState,
        goal_xy: Optional[Tuple[float, float]],
        dt_s: float = 1.0 / 30.0,
    ) -> FlightCommand:
        del dt_s  # Stateless PD/PID rate-damped flight laws run deterministically on state.
        if goal_xy is None:
            raw_gx, raw_gy = self._select_cruise_target(state)
            base_mode = "CRUISE"
        else:
            raw_gx, raw_gy = goal_xy
            base_mode = "WAYPOINT"

        # World boundary guardrail: steer back inward if approaching edge of San Andreas.
        if abs(state.x) > 2720.0 or abs(state.y) > 2720.0:
            raw_gx = clamp(state.x, -2200.0, 2200.0)
            raw_gy = clamp(state.y, -2200.0, 2200.0)
            base_mode = "BOUNDARY"

        nav_x, nav_y, detour_active, side, zone_warn = resolve_restricted_target(
            state.x,
            state.y,
            raw_gx,
            raw_gy,
            margin_m=self.cfg.aircraft_restricted_margin_m,
            prev_side=self._detour_side,
        )
        self._detour_side = side

        mode = f"AVOID:{zone_warn}" if detour_active and zone_warn else base_mode
        remaining_m = math.hypot(raw_gx - state.x, raw_gy - state.y)
        nav_dist = math.hypot(nav_x - state.x, nav_y - state.y)

        min_alt = (
            self.cfg.plane_min_altitude_m if state.is_plane else self.cfg.heli_min_altitude_m
        )
        safe_alt = compute_safe_altitude(
            x=state.x,
            y=state.y,
            heading=state.heading,
            speed_mps=state.speed_mps,
            min_alt_m=min_alt,
            terrain_clearance_m=self.cfg.aircraft_terrain_clearance_m,
            obstacle_clearance_m=self.cfg.aircraft_obstacle_clearance_m,
            terrain_grid=self.terrain_grid,
            is_plane=state.is_plane,
        )

        if state.is_plane:
            return self._compute_plane(state, nav_x, nav_y, nav_dist, remaining_m, safe_alt, mode, zone_warn)
        return self._compute_heli(state, nav_x, nav_y, nav_dist, remaining_m, safe_alt, mode, zone_warn)

    def _compute_heli(
        self,
        state: VehicleState,
        nav_x: float,
        nav_y: float,
        nav_dist: float,
        remaining_m: float,
        safe_alt: float,
        mode: str,
        zone_warn: str,
    ) -> FlightCommand:
        target_kmh = self.cfg.heli_cruise_speed_kmh
        alt_err = safe_alt - state.z

        # Altitude / collective control (W/S).
        # Helicopters need continuous positive collective (~0.45) to maintain lift.
        target_vz = clamp(0.28 * alt_err, -6.5, 9.0)
        u_throttle = clamp(0.45 + 0.16 * (target_vz - state.vz_mps), -0.55, 1.0)

        # Hover cleanly at destination instead of disengaging mid-air.
        if mode == "WAYPOINT" and remaining_m < 65.0:
            hx, hy = math.cos(state.heading), math.sin(state.heading)
            rx, ry = -hy, hx
            v_fwd = state.vx_mps * hx + state.vy_mps * hy
            v_right = state.vx_mps * rx + state.vy_mps * ry

            target_pitch = clamp(0.032 * v_fwd, -0.18, 0.18)
            target_roll = clamp(-0.032 * v_right, -0.18, 0.18)
            u_pitch = clamp(2.8 * (target_pitch - state.pitch_rad) - 0.55 * state.pitch_rate, -1.0, 1.0)
            u_roll = clamp(2.8 * (target_roll - state.roll_rad) - 0.55 * state.roll_rate, -1.0, 1.0)
            u_yaw = clamp(-0.35 * state.yaw_rate, -0.6, 0.6)
            return FlightCommand(
                u_throttle=u_throttle,
                u_pitch=u_pitch,
                u_roll=u_roll,
                u_yaw=u_yaw,
                target_kmh=0.0,
                target_alt_m=safe_alt,
                remaining_m=remaining_m,
                mode="HOVER",
                zone_warning=zone_warn,
            )

        desired_heading = math.atan2(nav_y - state.y, nav_x - state.x)
        desired_heading = self._apply_obstacle_steering_bias(
            state, desired_heading, self.cfg.aircraft_obstacle_clearance_m
        )
        heading_err = wrap_angle(desired_heading - state.heading)

        # Climb-first safety: if dangerously low or climbing steeply, level wings and climb first.
        if alt_err > 28.0:
            u_throttle = 1.0
            desired_speed_mps = 12.0 if state.z > 25.0 else 4.0
            mode = "CLIMB" if mode not in ("BOUNDARY",) and not mode.startswith("AVOID:") else mode
        else:
            arrive_scale = clamp(remaining_m / 140.0, 0.35, 1.0) if mode == "WAYPOINT" else 1.0
            desired_speed_mps = (target_kmh / 3.6) * arrive_scale
            if abs(heading_err) > 0.75:
                desired_speed_mps = min(desired_speed_mps, 16.0)

        hx, hy = math.cos(state.heading), math.sin(state.heading)
        rx, ry = -hy, hx
        v_fwd = state.vx_mps * hx + state.vy_mps * hy
        v_right = state.vx_mps * rx + state.vy_mps * ry

        # Nose down (negative pitch) accelerates helicopter forward.
        speed_err = desired_speed_mps - v_fwd
        target_pitch = clamp(-0.015 * speed_err, -0.28, 0.18)
        u_pitch = clamp(2.8 * (target_pitch - state.pitch_rad) - 0.55 * state.pitch_rate, -1.0, 1.0)

        # Gentle coordinated bank + lateral drift damping (A/D) plus rudder yaw (Q/E).
        target_roll = clamp(-0.35 * heading_err - 0.025 * v_right, -0.30, 0.30)
        u_roll = clamp(2.8 * (target_roll - state.roll_rad) - 0.55 * state.roll_rate, -1.0, 1.0)
        u_yaw = clamp(1.35 * heading_err - 0.38 * state.yaw_rate, -1.0, 1.0)

        return FlightCommand(
            u_throttle=u_throttle,
            u_pitch=u_pitch,
            u_roll=u_roll,
            u_yaw=u_yaw,
            target_kmh=desired_speed_mps * 3.6,
            target_alt_m=safe_alt,
            remaining_m=remaining_m,
            mode=mode,
            zone_warning=zone_warn,
        )

    def _compute_plane(
        self,
        state: VehicleState,
        nav_x: float,
        nav_y: float,
        nav_dist: float,
        remaining_m: float,
        safe_alt: float,
        mode: str,
        zone_warn: str,
    ) -> FlightCommand:
        target_kmh = self.cfg.plane_cruise_speed_kmh
        horiz_speed = math.hypot(state.vx_mps, state.vy_mps)

        # Orbit around arrived waypoint rather than diving or stalling.
        if mode == "WAYPOINT" and remaining_m < 220.0:
            orbit_r = 220.0
            ang = math.atan2(state.y - nav_y, state.x - nav_x)
            look_ang = ang + self._orbit_dir * 0.55
            nav_x = nav_x + orbit_r * math.cos(look_ang)
            nav_y = nav_y + orbit_r * math.sin(look_ang)
            mode = "ORBIT"

        desired_heading = math.atan2(nav_y - state.y, nav_x - state.x)
        desired_heading = self._apply_obstacle_steering_bias(
            state, desired_heading, self.cfg.aircraft_obstacle_clearance_m
        )
        heading_err = wrap_angle(desired_heading - state.heading)
        alt_err = safe_alt - state.z

        # Takeoff / low-speed anti-stall guard.
        if horiz_speed < 34.0:
            u_throttle = 1.0
            target_pitch = 0.14 if horiz_speed > 20.0 else 0.02
            target_roll = 0.0
            u_pitch = clamp(3.0 * (target_pitch - state.pitch_rad) - 0.60 * state.pitch_rate, -1.0, 1.0)
            u_roll = clamp(3.0 * (target_roll - state.roll_rad) - 0.60 * state.roll_rate, -1.0, 1.0)
            u_yaw = clamp(1.1 * heading_err - 0.35 * state.yaw_rate, -0.7, 0.7)
            return FlightCommand(
                u_throttle=u_throttle,
                u_pitch=u_pitch,
                u_roll=u_roll,
                u_yaw=u_yaw,
                target_kmh=target_kmh,
                target_alt_m=safe_alt,
                remaining_m=remaining_m,
                mode="TAKEOFF" if mode not in ("BOUNDARY",) and not mode.startswith("AVOID:") else mode,
                zone_warning=zone_warn,
            )

        # Altitude hold via pitch (with bank compensation so turns don't lose altitude).
        target_vz = clamp(0.22 * alt_err, -10.0, 12.0)
        target_pitch = clamp(
            0.03 + 0.024 * (target_vz - state.vz_mps) + 0.12 * abs(state.roll_rad),
            -0.24,
            0.28,
        )
        u_pitch = clamp(3.2 * (target_pitch - state.pitch_rad) - 0.65 * state.pitch_rate, -1.0, 1.0)

        # Bank-to-turn (+roll = right wing down -> turns right, so -heading_err).
        max_roll = 0.52 if alt_err > 20.0 else 0.60
        target_roll = clamp(-1.15 * heading_err, -max_roll, max_roll)
        u_roll = clamp(3.0 * (target_roll - state.roll_rad) - 0.65 * state.roll_rate, -1.0, 1.0)

        # Gentle coordinated rudder assist.
        u_yaw = clamp(0.65 * heading_err - 0.30 * state.yaw_rate, -0.75, 0.75)

        # Airspeed hold (never cut throttle completely mid-flight to avoid stalls).
        target_mps = target_kmh / 3.6
        speed_err = target_mps - horiz_speed
        if alt_err > 15.0 or horiz_speed < 44.0:
            u_throttle = 1.0
        else:
            u_throttle = clamp(0.62 + 0.055 * speed_err, 0.25, 1.0)

        return FlightCommand(
            u_throttle=u_throttle,
            u_pitch=u_pitch,
            u_roll=u_roll,
            u_yaw=u_yaw,
            target_kmh=target_kmh,
            target_alt_m=safe_alt,
            remaining_m=remaining_m,
            mode=mode,
            zone_warning=zone_warn,
        )

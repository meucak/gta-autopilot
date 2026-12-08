"""3D Helicopter & Airplane autopilot with terrain/obstacle clearance and no-fly avoidance."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Set, Tuple

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.memory import VehicleState
from gta_autopilot.road_graph import NodeKey, RoadGraph, RoadNode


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
    NoFlyZone("AREA_69", cx=165.0, cy=1890.0, radius_m=420.0),
    NoFlyZone("EASTER_BASIN", cx=-1460.0, cy=430.0, radius_m=210.0),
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
    ObstacleZone("VERDANT_WEST_ROCK", cx=-438.0, cy=2500.0, radius_m=48.0, top_z_m=124.0),
    ObstacleZone("VERDANT_NW_MESA", cx=-665.0, cy=2580.0, radius_m=80.0, top_z_m=152.0),
)


@dataclass(frozen=True, slots=True)
class LandingStrip:
    """Navigable airport runway or parallel road landing strip."""

    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    ground_z: float
    width_m: float
    is_road: bool = False
    allow_dir_ab: bool = True
    allow_dir_ba: bool = True

    @property
    def length_m(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)

    @property
    def center_xy(self) -> Tuple[float, float]:
        return 0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1)

    def axis(self, direction: int = 1) -> Tuple[float, float, float, float, float]:
        """Return (thresh_x, thresh_y, ux, uy, heading_rad) for approach direction (+1 or -1)."""
        L = max(self.length_m, 1e-6)
        if direction >= 0:
            ux, uy = (self.x1 - self.x0) / L, (self.y1 - self.y0) / L
            return self.x0, self.y0, ux, uy, math.atan2(uy, ux)
        ux, uy = (self.x0 - self.x1) / L, (self.y0 - self.y1) / L
        return self.x1, self.y1, ux, uy, math.atan2(uy, ux)

    def project(self, x: float, y: float, direction: int = 1) -> Tuple[float, float]:
        """Return (along_m, xte_m) relative to threshold and approach centerline (+xte = left)."""
        tx, ty, ux, uy, _hdg = self.axis(direction)
        dx, dy = x - tx, y - ty
        along_m = dx * ux + dy * uy
        xte_m = dx * (-uy) + dy * ux
        return along_m, xte_m

    def distance_to_point(self, x: float, y: float) -> float:
        d2, _t = _segment_circle_distance_sq(self.x0, self.y0, self.x1, self.y1, x, y)
        return math.sqrt(d2)


# Verified against GTA San Andreas gta3.img official radar map centerlines & info.zon.
# SF Easter Bay uses over-water RWY 22 (NE->SW); LSIA uses over-ocean RWY 09 (W->E);
# Verdant Meadows uses RWY 09 (W->E); LV Airport allows both N->S (RWY 18) and S->N (RWY 36).
AIRPORT_RUNWAYS: Tuple[LandingStrip, ...] = (
    LandingStrip(
        "LSIA_MAIN",
        x0=1410.0,
        y0=-2498.0,
        x1=2082.0,
        y1=-2498.0,
        ground_z=13.5,
        width_m=36.0,
        allow_dir_ab=True,
        allow_dir_ba=False,
    ),
    LandingStrip(
        "LSIA_SOUTH",
        x0=1410.0,
        y0=-2594.0,
        x1=2082.0,
        y1=-2594.0,
        ground_z=13.5,
        width_m=32.0,
        allow_dir_ab=True,
        allow_dir_ba=False,
    ),
    LandingStrip(
        "LV_AIRPORT",
        x0=1483.0,
        y0=1184.0,
        x1=1483.0,
        y1=1796.0,
        ground_z=10.8,
        width_m=36.0,
        allow_dir_ab=True,
        allow_dir_ba=True,
    ),
    LandingStrip(
        "SF_EASTER_BAY",
        x0=-1660.0,
        y0=-164.0,
        x1=-1106.0,
        y1=390.0,
        ground_z=14.1,
        width_m=36.0,
        allow_dir_ab=False,
        allow_dir_ba=True,
    ),
    LandingStrip(
        "VERDANT_MEADOWS",
        x0=-70.0,
        y0=2503.0,
        x1=420.0,
        y1=2503.0,
        ground_z=17.2,
        width_m=28.0,
        allow_dir_ab=True,
        allow_dir_ba=False,
    ),
)


@dataclass(frozen=True, slots=True)
class AirportZone:
    """2D bounding box defining an airport perimeter for automatic plane Standard Approaches."""

    name: str
    runway_name: str
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    exclude_box: Optional[Tuple[float, float, float, float]] = None

    def contains(self, x: float, y: float) -> bool:
        if not (self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y):
            return False
        if self.exclude_box is not None:
            ex0, ex1, ey0, ey1 = self.exclude_box
            if ex0 <= x <= ex1 and ey0 <= y <= ey1:
                return False
        return True


AIRPORT_ZONES: Tuple[AirportZone, ...] = (
    AirportZone(
        "SF_EASTER_BAY",
        "SF_EASTER_BAY",
        min_x=-1795.0,
        max_x=-980.0,
        min_y=-730.0,
        max_y=520.0,
        exclude_box=(-1795.0, -1250.0, 260.0, 520.0),
    ),
    AirportZone("LSIA_MAIN", "LSIA_MAIN", min_x=1250.0, max_x=2200.0, min_y=-2740.0, max_y=-2180.0),
    AirportZone("LV_AIRPORT", "LV_AIRPORT", min_x=1240.0, max_x=1780.0, min_y=1120.0, max_y=1860.0),
    AirportZone("VERDANT_MEADOWS", "VERDANT_MEADOWS", min_x=-110.0, max_x=460.0, min_y=2410.0, max_y=2610.0),
)


def match_airport_zone(x: float, y: float) -> Optional[AirportZone]:
    """Return the AirportZone containing (x, y), or None if outside all 4 airports."""
    for zone in AIRPORT_ZONES:
        if zone.contains(x, y):
            return zone
    return None


def get_runway_by_name(name: str) -> Optional[LandingStrip]:
    """Look up an airport LandingStrip by exact runway name."""
    for rwy in AIRPORT_RUNWAYS:
        if rwy.name == name:
            return rwy
    return None


@dataclass(frozen=True, slots=True)
class StandardApproach:
    """Instrument approach procedure (STAR entry fixes + runway direction + glideslope)."""

    runway: LandingStrip
    direction: int
    star_waypoints: Tuple[Tuple[float, float, float], ...]
    glideslope_ratio: float = 0.105


def build_standard_approach(
    strip: LandingStrip,
    state_x: float,
    state_y: float,
    fallback_dir: int = 1,
) -> StandardApproach:
    """Build per-airport obstacle-free STAR approach waypoints and runway direction."""
    if strip.name == "SF_EASTER_BAY":
        # Over-water RWY 22 approach (NE -> SW over San Fierro Bay).
        iaf = (-575.0, 921.0, 115.0)
        if state_x < -900.0 and state_y < 0.0:
            wps: Tuple[Tuple[float, float, float], ...] = ((-550.0, 150.0, 145.0), (-420.0, 620.0, 130.0), iaf)
        elif state_x < -1050.0 and state_y >= 0.0:
            wps = ((-900.0, 1080.0, 155.0), iaf)
        elif state_y < 750.0:
            wps = ((-450.0, 720.0, 130.0), iaf)
        else:
            wps = (iaf,)
        return StandardApproach(runway=strip, direction=-1, star_waypoints=wps, glideslope_ratio=0.115)

    if strip.name in ("LSIA_MAIN", "LSIA_SOUTH"):
        # Over-ocean RWY 09 approach (West -> East, strictly clear of LS skyscrapers & docks).
        y_rwy = strip.y0
        iaf = (610.0, y_rwy, 105.0)
        if state_y > -1850.0 and state_x < 2100.0:
            # Arriving from North (Verdant / LV / Vinewood): swing West over Santa Maria Beach / Pacific Ocean.
            wps = ((420.0, -1950.0, 145.0), (420.0, y_rwy, 125.0), iaf)
        elif state_y > -1850.0 and state_x >= 2100.0:
            # Arriving from far NE (Palomino / LV East): stay east of downtown, then swing south over ocean.
            wps = ((2400.0, -2700.0, 155.0), (1350.0, -2950.0, 145.0), (480.0, -2850.0, 130.0), iaf)
        elif state_x > 1000.0:
            # Arriving from South/East near docks: swing south over open ocean.
            wps = ((1350.0, -2950.0, 145.0), (480.0, -2850.0, 130.0), iaf)
        elif state_y > -2200.0:
            wps = ((450.0, y_rwy, 125.0), iaf)
        else:
            wps = (iaf,)
        return StandardApproach(runway=strip, direction=1, star_waypoints=wps, glideslope_ratio=0.115)

    if strip.name == "LV_AIRPORT":
        # Straight North or South desert/highway corridor west of LV Strip.
        if state_y >= 1500.0:
            iaf = (1483.0, 2596.0, 105.0)
            wps = ((1650.0, 2680.0, 145.0), iaf) if state_x > 1750.0 else (iaf,)
            return StandardApproach(runway=strip, direction=-1, star_waypoints=wps, glideslope_ratio=0.115)
        iaf = (1483.0, 384.0, 105.0)
        wps = ((1650.0, 300.0, 145.0), iaf) if state_x > 1750.0 else (iaf,)
        return StandardApproach(runway=strip, direction=1, star_waypoints=wps, glideslope_ratio=0.115)

    if strip.name == "VERDANT_MEADOWS":
        # West -> East RWY 09 via open northern valley (clears 152m NW mesa & 124m spire at (-438, 2500)).
        canyon_north = (-580.0, 2700.0, 130.0)
        iaf = (-440.0, 2568.0, 78.0)
        if state_x > -450.0:
            wps = ((150.0, 2860.0, 155.0), (-1350.0, 2860.0, 155.0), (-950.0, 2760.0, 155.0), canyon_north, iaf)
        elif state_y < 2350.0:
            wps = ((-1080.0, 2760.0, 162.0), canyon_north, iaf)
        else:
            wps = (canyon_north, iaf)
        return StandardApproach(runway=strip, direction=1, star_waypoints=wps, glideslope_ratio=0.130)

    return StandardApproach(runway=strip, direction=fallback_dir, star_waypoints=(), glideslope_ratio=0.105)


def _final_target_xte(strip: LandingStrip, direction: int, along_m: float) -> float:
    """Lateral centerline offset during final approach (0.0 except Verdant canyon S-merge)."""
    if strip.name == "VERDANT_MEADOWS" and direction == 1:
        if along_m <= -360.0:
            return 65.0
        if along_m < -180.0:
            return 65.0 * ((-180.0 - along_m) / 180.0)
    return 0.0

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


def _point_in_no_fly_or_skyline(
    x: float,
    y: float,
    margin_m: float = 140.0,
    zones: Tuple[NoFlyZone, ...] = NO_FLY_ZONES,
    obstacles: Tuple[ObstacleZone, ...] = OBSTACLE_ZONES,
) -> bool:
    for z in zones:
        if math.hypot(x - z.cx, y - z.cy) < z.radius_m + margin_m:
            return True
    for obs in obstacles:
        if obs.top_z_m > 180.0 and math.hypot(x - obs.cx, y - obs.cy) < obs.radius_m * 0.7:
            return True
    return False


def find_road_landing_strip(
    road_graph: Optional[RoadGraph],
    target_x: float,
    target_y: float,
    search_radius_m: float = 550.0,
    min_length_m: float = 150.0,
) -> Optional[LandingStrip]:
    """Synthesize the straightest, widest road landing strip near target_xy."""
    if road_graph is None or not getattr(road_graph, "nodes", None):
        return None

    nodes = road_graph.nodes
    adj = road_graph.adj
    r_sq = search_radius_m * search_radius_m

    local_keys: List[NodeKey] = []
    grid = getattr(road_graph, "_grid", None)
    cell_size = getattr(road_graph, "cell_size", 50.0)
    if grid is not None and cell_size > 0:
        cx0 = int(math.floor(target_x / cell_size))
        cy0 = int(math.floor(target_y / cell_size))
        rc = int(math.ceil(search_radius_m / cell_size)) + 1
        for gx in range(cx0 - rc, cx0 + rc + 1):
            for gy in range(cy0 - rc, cy0 + rc + 1):
                for k in grid.get((gx, gy), ()):
                    n = nodes[k]
                    if (n.x - target_x) ** 2 + (n.y - target_y) ** 2 <= r_sq:
                        local_keys.append(k)
    else:
        for k, n in nodes.items():
            if (n.x - target_x) ** 2 + (n.y - target_y) ** 2 <= r_sq:
                local_keys.append(k)

    local_set: Set[NodeKey] = {
        k
        for k in local_keys
        if nodes[k].z >= 1.0 and not _point_in_no_fly_or_skyline(nodes[k].x, nodes[k].y)
    }
    if len(local_set) < 2:
        return None

    undir_adj: Dict[NodeKey, Set[NodeKey]] = {k: set() for k in local_set}
    for u in local_set:
        for v in adj.get(u, ()):
            if v in local_set:
                undir_adj[u].add(v)
                undir_adj[v].add(u)

    # Deduplicate seed points per 25m cell to keep search <5 ms in dense downtown grids.
    seeds: List[NodeKey] = []
    seen_cells: Set[Tuple[int, int]] = set()
    for k in sorted(local_set, key=lambda kk: (nodes[kk].x - target_x) ** 2 + (nodes[kk].y - target_y) ** 2):
        n = nodes[k]
        cell = (int(math.floor(n.x / 25.0)), int(math.floor(n.y / 25.0)))
        if cell not in seen_cells:
            seen_cells.add(cell)
            seeds.append(k)

    def _walk_dir(
        start_k: NodeKey,
        first_k: Optional[NodeKey],
        ux: float,
        uy: float,
        origin_x: float,
        origin_y: float,
        visited: Set[NodeKey],
    ) -> Tuple[List[RoadNode], float]:
        chain: List[RoadNode] = []
        max_dev = 0.0
        dist_acc = 0.0
        cur_k = start_k
        cur_n = nodes[cur_k]

        if first_k is not None and first_k not in visited:
            nxt_n = nodes[first_k]
            seg_len = math.hypot(nxt_n.x - cur_n.x, nxt_n.y - cur_n.y)
            if seg_len >= 2.0 and abs(nxt_n.z - cur_n.z) / seg_len <= 0.08:
                visited.add(first_k)
                chain.append(nxt_n)
                dist_acc += seg_len
                cur_k = first_k
                cur_n = nxt_n
            else:
                return chain, max_dev

        while dist_acc < 220.0:
            best_cand: Optional[NodeKey] = None
            best_dot = 0.965
            best_dev = 0.0
            best_len = 0.0
            for cand_k in undir_adj.get(cur_k, ()):
                if cand_k in visited:
                    continue
                cand_n = nodes[cand_k]
                dx = cand_n.x - cur_n.x
                dy = cand_n.y - cur_n.y
                seg_len = math.hypot(dx, dy)
                if seg_len < 2.0:
                    continue
                if abs(cand_n.z - cur_n.z) / seg_len > 0.08:
                    continue
                dot = (dx / seg_len) * ux + (dy / seg_len) * uy
                if dot < best_dot:
                    continue
                perp = abs((cand_n.x - origin_x) * (-uy) + (cand_n.y - origin_y) * ux)
                if perp > 6.5:
                    continue
                best_dot = dot
                best_cand = cand_k
                best_dev = perp
                best_len = seg_len
            if best_cand is None:
                break
            visited.add(best_cand)
            chain.append(nodes[best_cand])
            max_dev = max(max_dev, best_dev)
            dist_acc += best_len
            cur_k = best_cand
            cur_n = nodes[cur_k]
        return chain, max_dev

    best_score = -float("inf")
    best_strip: Optional[LandingStrip] = None
    tested_pairs: Set[Tuple[NodeKey, NodeKey]] = set()

    for u_k in seeds:
        u_n = nodes[u_k]
        for v_k in undir_adj.get(u_k, ()):
            pair = (u_k, v_k) if u_k < v_k else (v_k, u_k)
            if pair in tested_pairs:
                continue
            tested_pairs.add(pair)
            v_n = nodes[v_k]
            dx, dy = v_n.x - u_n.x, v_n.y - u_n.y
            seg_len = math.hypot(dx, dy)
            if seg_len < 2.0 or abs(v_n.z - u_n.z) / seg_len > 0.08:
                continue
            ux, uy = dx / seg_len, dy / seg_len
            visited: Set[NodeKey] = {u_k}
            fwd_nodes, fwd_dev = _walk_dir(u_k, v_k, ux, uy, u_n.x, u_n.y, visited)
            bwd_nodes, bwd_dev = _walk_dir(u_k, None, -ux, -uy, u_n.x, u_n.y, visited)
            full_nodes = list(reversed(bwd_nodes)) + [u_n] + fwd_nodes
            if len(full_nodes) < 2:
                continue

            a_n, b_n = full_nodes[0], full_nodes[-1]
            chord_len = math.hypot(b_n.x - a_n.x, b_n.y - a_n.y)
            if chord_len < min_length_m:
                continue
            zs = sorted(n.z for n in full_nodes)
            if zs[-1] - zs[0] > 7.0:
                continue
            mx, my = 0.5 * (a_n.x + b_n.x), 0.5 * (a_n.y + b_n.y)
            if (
                _point_in_no_fly_or_skyline(a_n.x, a_n.y)
                or _point_in_no_fly_or_skyline(mx, my)
                or _point_in_no_fly_or_skyline(b_n.x, b_n.y)
            ):
                continue

            avg_width = sum(n.width for n in full_nodes) / len(full_nodes)
            hwy_frac = sum(1 for n in full_nodes if n.is_highway) / len(full_nodes)
            dist_target = math.hypot(mx - target_x, my - target_y)
            max_dev = max(fwd_dev, bwd_dev)
            score = (
                min(chord_len, 380.0)
                + 22.0 * avg_width
                + (80.0 if hwy_frac >= 0.5 else 0.0)
                - 0.35 * dist_target
                - 12.0 * max_dev
            )
            if score > best_score:
                best_score = score
                best_strip = LandingStrip(
                    name="ROAD_STRIP",
                    x0=a_n.x,
                    y0=a_n.y,
                    x1=b_n.x,
                    y1=b_n.y,
                    ground_z=zs[len(zs) // 2],
                    width_m=max(10.0, avg_width),
                    is_road=True,
                )

    return best_strip


def select_plane_landing_strip(
    road_graph: Optional[RoadGraph],
    target_x: float,
    target_y: float,
    cfg: AutopilotConfig,
    runways: Tuple[LandingStrip, ...] = AIRPORT_RUNWAYS,
) -> Optional[LandingStrip]:
    """Select an airport runway within radius, else a parallel road landing strip."""
    nearest_rwy: Optional[LandingStrip] = None
    nearest_d = float("inf")
    for rwy in runways:
        d = rwy.distance_to_point(target_x, target_y)
        if d < nearest_d:
            nearest_d = d
            nearest_rwy = rwy

    if nearest_rwy is not None and nearest_d <= cfg.plane_runway_search_radius_m:
        return nearest_rwy

    road_strip = find_road_landing_strip(
        road_graph,
        target_x,
        target_y,
        search_radius_m=cfg.plane_road_strip_search_m,
        min_length_m=cfg.plane_road_strip_min_length_m,
    )
    if road_strip is not None:
        return road_strip

    if nearest_rwy is not None and nearest_d <= 2600.0:
        return nearest_rwy
    return None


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
    gear_toggle: bool = False
    landed: bool = False
    strip_name: str = ""


class FlightAutopilot:
    """Closed-loop 3D guidance and flight control for Helicopters and Airplanes."""

    def __init__(
        self,
        cfg: AutopilotConfig,
        terrain_grid: Optional[TerrainGrid] = None,
        road_graph: Optional[RoadGraph] = None,
    ) -> None:
        self.cfg = cfg
        self.terrain_grid = terrain_grid
        self.road_graph = road_graph
        self._detour_side = 0
        self._cruise_idx: Optional[int] = None
        self._orbit_dir = 1
        self._land_requested = False
        self._land_phase = ""
        self._active_strip: Optional[LandingStrip] = None
        self._approach_dir = 1
        self._takeoff_heading: Optional[float] = None
        self._takeoff_ground_z = 0.0
        self._takeoff_strip: Optional[LandingStrip] = None
        self._takeoff_dir = 1
        self._takeoff_aligned = False
        self._heli_touch_s = 0.0
        self._gear_pulse_s = 0.0
        self._gear_cd_s = 0.0
        self._go_around_s = 0.0
        self._land_target_xy: Optional[Tuple[float, float]] = None
        self._star_waypoints: List[Tuple[float, float, float]] = []
        self._active_glideslope = 0.105
        self._land_goal_origin: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self._detour_side = 0
        self._cruise_idx = None
        self.abort_landing()

    def abort_landing(self) -> None:
        self._land_requested = False
        self._land_phase = ""
        self._active_strip = None
        self._approach_dir = 1
        self._takeoff_heading = None
        self._takeoff_ground_z = 0.0
        self._takeoff_strip = None
        self._takeoff_dir = 1
        self._takeoff_aligned = False
        self._heli_touch_s = 0.0
        self._gear_pulse_s = 0.0
        self._gear_cd_s = 0.0
        self._go_around_s = 0.0
        self._land_target_xy = None
        self._star_waypoints = []
        self._active_glideslope = 0.105
        self._land_goal_origin = None

    def toggle_landing(
        self, state: VehicleState, goal_xy: Optional[Tuple[float, float]] = None
    ) -> bool:
        """Toggle manual F6 Auto-Land request on or off; returns new active state."""
        if self._land_requested or self._land_phase.startswith(
            (
                "HELI_APPROACH",
                "HELI_ALIGN",
                "HELI_DESCENT",
                "HELI_FLARE",
                "PLANE_STAR",
                "PLANE_INTERCEPT",
                "PLANE_FINAL",
                "PLANE_FLARE",
                "PLANE_ROLLOUT",
                "PLANE_GO_AROUND",
            )
        ):
            self.abort_landing()
            return False
        self._land_requested = True
        self._land_phase = ""
        self._active_strip = None
        self._heli_touch_s = 0.0
        if goal_xy is not None and math.hypot(goal_xy[0] - state.x, goal_xy[1] - state.y) <= 1400.0:
            self._land_target_xy = goal_xy
        else:
            self._land_target_xy = (state.x, state.y)
        return True

    def _step_gear(self, state: VehicleState, want_down: bool, dt_s: float) -> bool:
        if dt_s > 0.0 and self._gear_cd_s > 0.0:
            self._gear_cd_s = max(0.0, self._gear_cd_s - dt_s)
        if self._gear_pulse_s > 0.0:
            self._gear_pulse_s = max(0.0, self._gear_pulse_s - max(0.0, dt_s))
            return True
        if not state.has_retractable_gear or self._gear_cd_s > 0.0:
            return False
        status = state.landing_gear_status
        mismatch = (want_down and status > 0.25) or ((not want_down) and status < 0.75)
        if mismatch:
            self._gear_pulse_s = 0.14
            self._gear_cd_s = 3.2
            return True
        return False

    def _ground_z_near(self, x: float, y: float) -> float:
        if self.terrain_grid is None:
            return 0.0
        return self.terrain_grid.max_elevation_near(x, y, radius_cells=0)

    def _detect_takeoff_runway(self, state: VehicleState) -> Tuple[Optional[LandingStrip], int]:
        """Return (strip, direction) for an airport runway within 85m, or road within 25m."""
        best_rwy: Optional[LandingStrip] = None
        best_d = 85.0
        for rwy in AIRPORT_RUNWAYS:
            d = rwy.distance_to_point(state.x, state.y)
            if d <= best_d:
                best_d = d
                best_rwy = rwy

        if best_rwy is not None:
            along_ab, _ = best_rwy.project(state.x, state.y, 1)
            rem_ab = best_rwy.length_m - along_ab
            rem_ba = along_ab
            if rem_ab >= 160.0 and rem_ba < 160.0:
                return best_rwy, 1
            if rem_ba >= 160.0 and rem_ab < 160.0:
                return best_rwy, -1
            err_ab = abs(wrap_angle(best_rwy.axis(1)[4] - state.heading))
            err_ba = abs(wrap_angle(best_rwy.axis(-1)[4] - state.heading))
            return best_rwy, (1 if err_ab <= err_ba else -1)

        if self.road_graph is not None:
            road_strip = find_road_landing_strip(
                self.road_graph,
                state.x,
                state.y,
                search_radius_m=80.0,
                min_length_m=90.0,
            )
            if road_strip is not None and road_strip.distance_to_point(state.x, state.y) <= 25.0:
                err_ab = abs(wrap_angle(road_strip.axis(1)[4] - state.heading))
                err_ba = abs(wrap_angle(road_strip.axis(-1)[4] - state.heading))
                return road_strip, (1 if err_ab <= err_ba else -1)

        return None, 1

    def _choose_strip_direction(self, state: VehicleState, strip: LandingStrip) -> int:
        best_dir = 1 if strip.allow_dir_ab else -1
        best_cost = float("inf")
        for d in (1, -1):
            if d == 1 and not strip.allow_dir_ab:
                continue
            if d == -1 and not strip.allow_dir_ba:
                continue
            tx, ty, ux, uy, rwy_hdg = strip.axis(d)
            iaf_x = tx - 850.0 * ux
            iaf_y = ty - 850.0 * uy
            in_nfz = any(
                math.hypot(iaf_x - z.cx, iaf_y - z.cy) < z.radius_m + self.cfg.aircraft_restricted_margin_m
                for z in NO_FLY_ZONES
            )
            dist_iaf = math.hypot(iaf_x - state.x, iaf_y - state.y)
            hdg_pen = 180.0 * abs(wrap_angle(rwy_hdg - state.heading))
            cost = dist_iaf + hdg_pen + (5000.0 if in_nfz else 0.0)
            if cost < best_cost:
                best_cost = cost
                best_dir = d
        return best_dir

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
            return self._compute_plane(
                state,
                nav_x,
                nav_y,
                nav_dist,
                remaining_m,
                safe_alt,
                mode,
                zone_warn,
                goal_xy=goal_xy,
                base_mode=base_mode,
                dt_s=dt_s,
            )
        return self._compute_heli(
            state,
            nav_x,
            nav_y,
            nav_dist,
            remaining_m,
            safe_alt,
            mode,
            zone_warn,
            goal_xy=goal_xy,
            base_mode=base_mode,
            dt_s=dt_s,
        )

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
        *,
        goal_xy: Optional[Tuple[float, float]] = None,
        base_mode: str = "CRUISE",
        dt_s: float = 1.0 / 30.0,
    ) -> FlightCommand:
        hx, hy = math.cos(state.heading), math.sin(state.heading)
        rx, ry = -hy, hx
        v_fwd = state.vx_mps * hx + state.vy_mps * hy
        v_right = state.vx_mps * rx + state.vy_mps * ry
        horiz_spd = math.hypot(state.vx_mps, state.vy_mps)

        want_auto_land = bool(
            self._land_requested
            or (
                self.cfg.aircraft_auto_land_at_waypoint
                and base_mode == "WAYPOINT"
                and remaining_m < 140.0
                and self._land_phase == ""
            )
        )
        if want_auto_land and not self._land_phase.startswith("HELI_"):
            if self._land_target_xy is None:
                if goal_xy is not None and (
                    not self._land_requested
                    or math.hypot(goal_xy[0] - state.x, goal_xy[1] - state.y) <= 1400.0
                ):
                    self._land_target_xy = goal_xy
                else:
                    self._land_target_xy = (state.x, state.y)
            self._land_phase = "HELI_APPROACH"
            self._heli_touch_s = 0.0

        # Active Helicopter Landing state machine
        if self._land_phase in ("HELI_APPROACH", "HELI_ALIGN", "HELI_DESCENT", "HELI_FLARE", "LANDED"):
            lx, ly = self._land_target_xy if self._land_target_xy is not None else (nav_x, nav_y)
            ground_est = self._ground_z_near(lx, ly)
            dx_l, dy_l = lx - state.x, ly - state.y
            dist = math.hypot(dx_l, dy_l)

            if self._land_phase == "LANDED":
                return FlightCommand(
                    u_throttle=0.0,
                    u_pitch=0.0,
                    u_roll=0.0,
                    u_yaw=0.0,
                    target_kmh=0.0,
                    target_alt_m=state.z,
                    remaining_m=dist,
                    mode="LANDED",
                    zone_warning=zone_warn,
                    landed=True,
                )

            if self._land_phase == "HELI_APPROACH":
                if dist <= 18.0:
                    self._land_phase = "HELI_ALIGN"
                else:
                    tgt_x, tgt_y, _det, _s, zw = resolve_restricted_target(
                        state.x,
                        state.y,
                        lx,
                        ly,
                        margin_m=self.cfg.aircraft_restricted_margin_m,
                        prev_side=self._detour_side,
                    )
                    des_hdg = math.atan2(tgt_y - state.y, tgt_x - state.x)
                    hdg_err = wrap_angle(des_hdg - state.heading)
                    des_spd = clamp(dist * 0.25, 4.0, 20.0)
                    if abs(hdg_err) > 0.70:
                        des_spd = min(des_spd, 8.0)
                    app_alt = max(ground_est + 28.0, min(state.z, ground_est + 45.0))
                    target_vz = clamp(0.28 * (app_alt - state.z), -5.0, 6.0)
                    u_throttle = clamp(0.45 + 0.16 * (target_vz - state.vz_mps), -0.55, 1.0)
                    target_pitch = clamp(-0.018 * (des_spd - v_fwd), -0.24, 0.18)
                    u_pitch = clamp(2.8 * (target_pitch - state.pitch_rad) - 0.55 * state.pitch_rate, -1.0, 1.0)
                    target_roll = clamp(-0.35 * hdg_err - 0.025 * v_right, -0.28, 0.28)
                    u_roll = clamp(2.8 * (target_roll - state.roll_rad) - 0.55 * state.roll_rate, -1.0, 1.0)
                    u_yaw = clamp(1.35 * hdg_err - 0.38 * state.yaw_rate, -1.0, 1.0)
                    return FlightCommand(
                        u_throttle=u_throttle,
                        u_pitch=u_pitch,
                        u_roll=u_roll,
                        u_yaw=u_yaw,
                        target_kmh=des_spd * 3.6,
                        target_alt_m=app_alt,
                        remaining_m=dist,
                        mode="LAND:APPR",
                        zone_warning=zw or zone_warn,
                    )

            if self._land_phase == "HELI_ALIGN":
                if dist <= 7.5 and horiz_spd <= 2.2:
                    self._land_phase = "HELI_DESCENT"
                    self._heli_touch_s = 0.0
                else:
                    hold_alt = max(ground_est + 22.0, min(state.z, ground_est + 28.0))
                    target_vz = clamp(0.28 * (hold_alt - state.z), -4.5, 5.0)
                    u_throttle = clamp(0.45 + 0.18 * (target_vz - state.vz_mps), -0.55, 1.0)
                    fwd_err = dx_l * hx + dy_l * hy
                    right_err = dx_l * rx + dy_l * ry
                    des_v_fwd = clamp(0.35 * fwd_err, -6.0, 6.0)
                    des_v_right = clamp(0.35 * right_err, -6.0, 6.0)
                    target_pitch = clamp(-0.028 * (des_v_fwd - v_fwd), -0.22, 0.22)
                    target_roll = clamp(0.028 * (des_v_right - v_right), -0.22, 0.22)
                    u_pitch = clamp(2.8 * (target_pitch - state.pitch_rad) - 0.55 * state.pitch_rate, -1.0, 1.0)
                    u_roll = clamp(2.8 * (target_roll - state.roll_rad) - 0.55 * state.roll_rate, -1.0, 1.0)
                    u_yaw = clamp(-0.35 * state.yaw_rate, -0.6, 0.6)
                    return FlightCommand(
                        u_throttle=u_throttle,
                        u_pitch=u_pitch,
                        u_roll=u_roll,
                        u_yaw=u_yaw,
                        target_kmh=0.0,
                        target_alt_m=hold_alt,
                        remaining_m=dist,
                        mode="LAND:ALIGN",
                        zone_warning=zone_warn,
                    )

            # HELI_DESCENT / HELI_FLARE
            if dist > 14.0 and state.z > ground_est + 18.0:
                self._land_phase = "HELI_ALIGN"
                self._heli_touch_s = 0.0
            touching = (state.num_contact_wheels > 0 and horiz_spd < 4.5 and abs(state.vz_mps) < 2.8) or (
                state.z <= ground_est + 4.0 and abs(state.vz_mps) < 0.25 and horiz_spd < 2.5
            )
            if touching:
                self._heli_touch_s += max(0.0, dt_s)
                if self._heli_touch_s >= 0.45:
                    self._land_phase = "LANDED"
                    return FlightCommand(
                        u_throttle=0.0,
                        u_pitch=0.0,
                        u_roll=0.0,
                        u_yaw=0.0,
                        target_kmh=0.0,
                        target_alt_m=state.z,
                        remaining_m=dist,
                        mode="LANDED",
                        zone_warning=zone_warn,
                        landed=True,
                    )
            else:
                self._heli_touch_s = 0.0

            if state.z <= ground_est + 7.5:
                self._land_phase = "HELI_FLARE"
                target_vz = -1.25
            else:
                self._land_phase = "HELI_DESCENT"
                target_vz = -3.6
            u_throttle = clamp(-0.12 + 0.36 * (target_vz - state.vz_mps), -0.80, 1.0)
            fwd_err = dx_l * hx + dy_l * hy
            right_err = dx_l * rx + dy_l * ry
            des_v_fwd = clamp(0.30 * fwd_err, -3.5, 3.5)
            des_v_right = clamp(0.30 * right_err, -3.5, 3.5)
            target_pitch = clamp(-0.030 * (des_v_fwd - v_fwd), -0.18, 0.18)
            target_roll = clamp(0.030 * (des_v_right - v_right), -0.18, 0.18)
            u_pitch = clamp(2.8 * (target_pitch - state.pitch_rad) - 0.55 * state.pitch_rate, -1.0, 1.0)
            u_roll = clamp(2.8 * (target_roll - state.roll_rad) - 0.55 * state.roll_rate, -1.0, 1.0)
            u_yaw = clamp(-0.35 * state.yaw_rate, -0.6, 0.6)
            return FlightCommand(
                u_throttle=u_throttle,
                u_pitch=u_pitch,
                u_roll=u_roll,
                u_yaw=u_yaw,
                target_kmh=0.0,
                target_alt_m=ground_est,
                remaining_m=dist,
                mode="LAND:FLARE" if self._land_phase == "HELI_FLARE" else "LAND:DESC",
                zone_warning=zone_warn,
            )

        # Automatic Helicopter Takeoff when starting on ground / pad
        ground_here = self._ground_z_near(state.x, state.y)
        if self._land_phase == "" and (
            state.num_contact_wheels > 0 or (state.z < ground_here + 10.0 and state.speed_mps < 6.0)
        ):
            self._land_phase = "HELI_TAKEOFF"
            self._takeoff_ground_z = state.z

        if self._land_phase == "HELI_TAKEOFF":
            if state.z >= self._takeoff_ground_z + 25.0:
                self._land_phase = ""
            else:
                u_pitch = clamp(2.8 * (0.0 - state.pitch_rad) - 0.55 * state.pitch_rate, -1.0, 1.0)
                u_roll = clamp(2.8 * (0.0 - state.roll_rad) - 0.55 * state.roll_rate, -1.0, 1.0)
                u_yaw = clamp(-0.35 * state.yaw_rate, -0.5, 0.5)
                return FlightCommand(
                    u_throttle=1.0,
                    u_pitch=u_pitch,
                    u_roll=u_roll,
                    u_yaw=u_yaw,
                    target_kmh=0.0,
                    target_alt_m=self._takeoff_ground_z + 25.0,
                    remaining_m=remaining_m,
                    mode="TAKEOFF",
                    zone_warning=zone_warn,
                )

        target_kmh = self.cfg.heli_cruise_speed_kmh
        alt_err = safe_alt - state.z

        # Altitude / collective control (W/S).
        # Helicopters need continuous positive collective (~0.45) to maintain lift.
        target_vz = clamp(0.28 * alt_err, -6.5, 9.0)
        u_throttle = clamp(0.45 + 0.16 * (target_vz - state.vz_mps), -0.55, 1.0)

        # Hover cleanly at destination when auto-land is disabled.
        if mode == "WAYPOINT" and remaining_m < 65.0:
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
        *,
        goal_xy: Optional[Tuple[float, float]] = None,
        base_mode: str = "CRUISE",
        dt_s: float = 1.0 / 30.0,
    ) -> FlightCommand:
        target_kmh = self.cfg.plane_cruise_speed_kmh
        horiz_speed = math.hypot(state.vx_mps, state.vy_mps)
        v_rotate = 40.0 if state.is_heavy_plane else 32.0
        v_app = 44.0 if state.is_heavy_plane else 38.0
        ground_here_pl = self._ground_z_near(state.x, state.y)
        airborne_for_land = (
            state.num_contact_wheels == 0
            and (state.z > ground_here_pl + 15.0 or horiz_speed >= 34.0)
        )

        # Invalidate an automatic (non-F6) approach if the user moved the ESC waypoint > 400m elsewhere.
        if (
            not self._land_requested
            and self._land_phase in ("PLANE_STAR", "PLANE_INTERCEPT", "PLANE_FINAL", "PLANE_GO_AROUND")
            and self._land_goal_origin is not None
            and self._active_strip is not None
        ):
            if goal_xy is None:
                self.abort_landing()
            else:
                orig_x, orig_y = self._land_goal_origin
                if math.hypot(goal_xy[0] - orig_x, goal_xy[1] - orig_y) > 400.0:
                    new_zone = match_airport_zone(goal_xy[0], goal_xy[1])
                    if new_zone is None or new_zone.runway_name != self._active_strip.name:
                        self.abort_landing()

        want_auto_land = bool(
            self._land_requested
            or (
                self.cfg.aircraft_auto_land_at_waypoint
                and airborne_for_land
                and base_mode == "WAYPOINT"
                and remaining_m < 1850.0
                and self._land_phase == ""
            )
        )
        if want_auto_land and not self._land_phase.startswith(
            ("PLANE_STAR", "PLANE_INTERCEPT", "PLANE_FINAL", "PLANE_FLARE", "PLANE_ROLLOUT", "PLANE_GO_AROUND", "LANDED")
        ):
            tx, ty = (
                self._land_target_xy
                if (self._land_requested and self._land_target_xy is not None)
                else (goal_xy if goal_xy is not None else (state.x, state.y))
            )
            if self._land_requested:
                strip = select_plane_landing_strip(self.road_graph, tx, ty, self.cfg)
            else:
                # Waypoint auto-land triggers ONLY when waypoint lies inside one of the 4 airport zones.
                zone = match_airport_zone(tx, ty)
                strip = get_runway_by_name(zone.runway_name) if zone is not None else None
            if strip is not None:
                fallback_dir = self._choose_strip_direction(state, strip)
                approach = build_standard_approach(strip, state.x, state.y, fallback_dir=fallback_dir)
                self._active_strip = approach.runway
                self._approach_dir = approach.direction
                self._active_glideslope = approach.glideslope_ratio
                self._star_waypoints = list(approach.star_waypoints)
                self._land_goal_origin = None if self._land_requested else (tx, ty)
                self._land_phase = "PLANE_STAR" if self._star_waypoints else "PLANE_INTERCEPT"
                self._go_around_s = 0.0

        # Active Airplane Standard Approach (STAR -> ILS Intercept -> Final -> Flare -> Rollout)
        if (
            self._land_phase
            in (
                "PLANE_STAR",
                "PLANE_INTERCEPT",
                "PLANE_FINAL",
                "PLANE_FLARE",
                "PLANE_ROLLOUT",
                "PLANE_GO_AROUND",
                "LANDED",
            )
            and self._active_strip is not None
        ):
            strip = self._active_strip
            tx, ty, ux, uy, rwy_hdg = strip.axis(self._approach_dir)
            along_m, xte_m = strip.project(state.x, state.y, self._approach_dir)
            ground_z = strip.ground_z

            td_along = 165.0 if (not strip.is_road and strip.length_m >= 450.0) else 25.0
            flare_min_along = td_along - 85.0 if td_along > 50.0 else -35.0

            if self._land_phase == "LANDED":
                return FlightCommand(
                    u_throttle=0.0,
                    u_pitch=0.0,
                    u_roll=0.0,
                    u_yaw=0.0,
                    target_kmh=0.0,
                    target_alt_m=ground_z,
                    remaining_m=0.0,
                    mode="LANDED",
                    zone_warning=zone_warn,
                    landed=True,
                    strip_name=strip.name,
                )

            if self._land_phase == "PLANE_ROLLOUT":
                if horiz_speed < 2.2:
                    self._land_phase = "LANDED"
                    return FlightCommand(
                        u_throttle=0.0,
                        u_pitch=0.0,
                        u_roll=0.0,
                        u_yaw=0.0,
                        target_kmh=0.0,
                        target_alt_m=ground_z,
                        remaining_m=0.0,
                        mode="LANDED",
                        zone_warning=zone_warn,
                        landed=True,
                        strip_name=strip.name,
                    )
                hdg_err = wrap_angle(rwy_hdg - state.heading)
                rollout_pitch = -0.04 if (state.num_contact_wheels == 0 and state.z > ground_z + 0.25) else 0.0
                u_pitch = clamp(3.0 * (rollout_pitch - state.pitch_rad) - 0.60 * state.pitch_rate, -1.0, 1.0)
                u_roll = clamp(3.0 * (0.0 - state.roll_rad) - 0.60 * state.roll_rate, -1.0, 1.0)
                u_yaw = clamp(1.4 * hdg_err - 0.05 * xte_m - 0.35 * state.yaw_rate, -0.85, 0.85)
                return FlightCommand(
                    u_throttle=-1.0,
                    u_pitch=u_pitch,
                    u_roll=u_roll,
                    u_yaw=u_yaw,
                    target_kmh=0.0,
                    target_alt_m=ground_z,
                    remaining_m=max(0.0, strip.length_m - along_m),
                    mode="LAND:ROLL",
                    zone_warning=zone_warn,
                    strip_name=strip.name,
                )

            if self._land_phase == "PLANE_FLARE":
                gear_toggle = self._step_gear(state, want_down=True, dt_s=dt_s)
                if along_m > max(120.0, strip.length_m - 25.0) and state.num_contact_wheels == 0 and state.z > ground_z + 5.0:
                    self._land_phase = "PLANE_GO_AROUND"
                    self._go_around_s = 0.0
                elif state.num_contact_wheels > 0 or (state.z <= ground_z + 0.6 and abs(state.vz_mps) < 2.2):
                    self._land_phase = "PLANE_ROLLOUT"
                    hdg_err = wrap_angle(rwy_hdg - state.heading)
                    return FlightCommand(
                        u_throttle=-1.0,
                        u_pitch=0.0,
                        u_roll=clamp(3.0 * (0.0 - state.roll_rad) - 0.60 * state.roll_rate, -1.0, 1.0),
                        u_yaw=clamp(1.4 * hdg_err - 0.05 * xte_m - 0.35 * state.yaw_rate, -0.85, 0.85),
                        target_kmh=0.0,
                        target_alt_m=ground_z,
                        remaining_m=max(0.0, strip.length_m - along_m),
                        mode="LAND:ROLL",
                        zone_warning=zone_warn,
                        strip_name=strip.name,
                    )
                else:
                    hdg_err = wrap_angle(rwy_hdg - state.heading)
                    agl = max(0.0, state.z - ground_z)
                    target_vz = clamp(-0.28 * agl - 0.6, -3.4, -1.0)
                    pitch_ff = math.asin(clamp(target_vz / max(horiz_speed, 26.0), -0.18, 0.05))
                    target_pitch = clamp(pitch_ff + 0.015 * (target_vz - state.vz_mps), -0.18, 0.10)
                    u_pitch = clamp(3.2 * (target_pitch - state.pitch_rad) - 0.65 * state.pitch_rate, -1.0, 1.0)
                    u_roll = clamp(3.0 * (0.0 - state.roll_rad) - 0.65 * state.roll_rate, -1.0, 1.0)
                    u_yaw = clamp(1.1 * hdg_err - 0.03 * xte_m - 0.30 * state.yaw_rate, -0.75, 0.75)
                    return FlightCommand(
                        u_throttle=-0.60 if horiz_speed > 32.0 else 0.0,
                        u_pitch=u_pitch,
                        u_roll=u_roll,
                        u_yaw=u_yaw,
                        target_kmh=105.0,
                        target_alt_m=ground_z,
                        remaining_m=max(0.0, td_along + 40.0 - along_m),
                        mode="LAND:FLARE",
                        zone_warning=zone_warn,
                        gear_toggle=gear_toggle,
                        strip_name=strip.name,
                    )

            if self._land_phase == "PLANE_GO_AROUND":
                self._go_around_s += max(0.0, dt_s)
                if self._go_around_s >= 7.0 and state.z >= ground_z + 95.0:
                    if not strip.is_road:
                        approach = build_standard_approach(strip, state.x, state.y, fallback_dir=self._approach_dir)
                        self._approach_dir = approach.direction
                        self._active_glideslope = approach.glideslope_ratio
                        self._star_waypoints = list(approach.star_waypoints)
                        self._land_phase = "PLANE_STAR" if self._star_waypoints else "PLANE_INTERCEPT"
                    else:
                        self._land_phase = "PLANE_INTERCEPT"
                    self._go_around_s = 0.0
                else:
                    hdg_err = wrap_angle(rwy_hdg - state.heading)
                    u_pitch = clamp(3.2 * (0.18 - state.pitch_rad) - 0.65 * state.pitch_rate, -1.0, 1.0)
                    u_roll = clamp(3.0 * (0.0 - state.roll_rad) - 0.65 * state.roll_rate, -1.0, 1.0)
                    u_yaw = clamp(0.85 * hdg_err - 0.30 * state.yaw_rate, -0.75, 0.75)
                    return FlightCommand(
                        u_throttle=1.0,
                        u_pitch=u_pitch,
                        u_roll=u_roll,
                        u_yaw=u_yaw,
                        target_kmh=target_kmh,
                        target_alt_m=ground_z + 115.0,
                        remaining_m=strip.distance_to_point(state.x, state.y),
                        mode="GO_AROUND",
                        zone_warning=zone_warn,
                        strip_name=strip.name,
                    )

            if self._land_phase == "PLANE_STAR":
                if not self._star_waypoints:
                    self._land_phase = "PLANE_INTERCEPT"
                else:
                    wx, wy, walt = self._star_waypoints[0]
                    target_xte = _final_target_xte(strip, self._approach_dir, along_m)
                    xte_err = xte_m - target_xte
                    min_cap_along = -400.0 if strip.name == "VERDANT_MEADOWS" else -1050.0
                    max_cap_xte = 55.0 if strip.name == "VERDANT_MEADOWS" else 110.0
                    if (
                        len(self._star_waypoints) == 1
                        and min_cap_along <= along_m <= -240.0
                        and abs(xte_err) < max_cap_xte
                        and abs(wrap_angle(rwy_hdg - state.heading)) < 0.50
                    ):
                        self._star_waypoints.clear()
                        self._land_phase = "PLANE_FINAL"
                    else:
                        if strip.name == "VERDANT_MEADOWS":
                            if len(self._star_waypoints) == 1:
                                pop_r = 95.0
                            elif len(self._star_waypoints) == 2:
                                pop_r = 115.0
                            else:
                                pop_r = 175.0
                        else:
                            pop_r = 175.0
                        if math.hypot(wx - state.x, wy - state.y) < pop_r:
                            self._star_waypoints.pop(0)
                            if not self._star_waypoints:
                                if (
                                    strip.name == "VERDANT_MEADOWS"
                                    and along_m >= -500.0
                                    and abs(xte_err) < 95.0
                                    and abs(wrap_angle(rwy_hdg - state.heading)) < 0.85
                                ):
                                    self._land_phase = "PLANE_FINAL"
                                else:
                                    self._land_phase = "PLANE_INTERCEPT"
                            else:
                                wx, wy, walt = self._star_waypoints[0]
                        if self._land_phase == "PLANE_STAR":
                            gear_toggle = self._step_gear(state, want_down=False, dt_s=dt_s)
                            tgt_x, tgt_y, _det, side, zw = resolve_restricted_target(
                                state.x,
                                state.y,
                                wx,
                                wy,
                                margin_m=self.cfg.aircraft_restricted_margin_m,
                                prev_side=self._detour_side,
                            )
                            self._detour_side = side
                            des_hdg = math.atan2(tgt_y - state.y, tgt_x - state.x)
                            hdg_err = wrap_angle(des_hdg - state.heading)
                            star_alt = max(walt, ground_here_pl + 45.0)
                            for obs in OBSTACLE_ZONES:
                                if obs.top_z_m > 160.0:
                                    if math.hypot(state.x - obs.cx, state.y - obs.cy) < obs.radius_m + 140.0:
                                        star_alt = max(star_alt, obs.top_z_m + 45.0)
                            alt_err_s = star_alt - state.z
                            target_vz = clamp(0.30 * alt_err_s, -11.0, 10.0)
                            pitch_ff = math.asin(clamp(target_vz / max(horiz_speed, 28.0), -0.34, 0.30))
                            target_pitch = clamp(
                                pitch_ff + 0.015 * (target_vz - state.vz_mps) + 0.08 * abs(state.roll_rad),
                                -0.28,
                                0.24,
                            )
                            u_pitch = clamp(3.2 * (target_pitch - state.pitch_rad) - 0.65 * state.pitch_rate, -1.0, 1.0)
                            target_roll = clamp(-1.10 * hdg_err, -0.55, 0.55)
                            u_roll = clamp(3.0 * (target_roll - state.roll_rad) - 0.65 * state.roll_rate, -1.0, 1.0)
                            u_yaw = clamp(0.65 * hdg_err - 0.30 * state.yaw_rate, -0.75, 0.75)
                            star_spd = max(v_app + 10.0, 48.0)
                            u_throttle = 1.0 if alt_err_s > 15.0 else clamp(0.58 + 0.055 * (star_spd - horiz_speed), -0.45, 1.0)
                            return FlightCommand(
                                u_throttle=u_throttle,
                                u_pitch=u_pitch,
                                u_roll=u_roll,
                                u_yaw=u_yaw,
                                target_kmh=star_spd * 3.6,
                                target_alt_m=star_alt,
                                remaining_m=math.hypot(wx - state.x, wy - state.y),
                                mode="LAND:STAR",
                                zone_warning=zw or zone_warn,
                                gear_toggle=gear_toggle,
                                strip_name=strip.name,
                            )

            if self._land_phase == "PLANE_INTERCEPT":
                iaf_x = tx - 820.0 * ux
                iaf_y = ty - 820.0 * uy
                dist_iaf = math.hypot(iaf_x - state.x, iaf_y - state.y)
                gear_toggle = self._step_gear(state, want_down=False, dt_s=dt_s)
                if (
                    -1050.0 <= along_m <= -220.0
                    and abs(xte_m) < 115.0
                    and abs(wrap_angle(rwy_hdg - state.heading)) < 0.52
                ):
                    self._land_phase = "PLANE_FINAL"
                else:
                    # Compact base/centerline standard approach intercept without Chiliad-scale excursions.
                    if along_m > -550.0 or (abs(xte_m) > 260.0 and abs(wrap_angle(rwy_hdg - state.heading)) > 1.35):
                        lat_side = 1.0 if xte_m >= 0.0 else -1.0
                        raw_ax = tx - 820.0 * ux + lat_side * 240.0 * (-uy)
                        raw_ay = ty - 820.0 * uy + lat_side * 240.0 * ux
                    else:
                        lead_m = clamp(abs(xte_m) * 1.4, 200.0, 420.0)
                        aim_along = min(-180.0, along_m + lead_m)
                        raw_ax = tx + aim_along * ux
                        raw_ay = ty + aim_along * uy
                    for obs in OBSTACLE_ZONES:
                        if obs.top_z_m > 180.0:
                            odx = raw_ax - obs.cx
                            ody = raw_ay - obs.cy
                            od = math.hypot(odx, ody)
                            safe_o = obs.radius_m + 120.0
                            if 1e-3 < od < safe_o:
                                raw_ax = obs.cx + safe_o * (odx / od)
                                raw_ay = obs.cy + safe_o * (ody / od)
                    tgt_x, tgt_y, _det, side, zw = resolve_restricted_target(
                        state.x,
                        state.y,
                        raw_ax,
                        raw_ay,
                        margin_m=self.cfg.aircraft_restricted_margin_m,
                        prev_side=self._detour_side,
                    )
                    self._detour_side = side
                    des_hdg = math.atan2(tgt_y - state.y, tgt_x - state.x)
                    des_hdg = self._apply_obstacle_steering_bias(
                        state, des_hdg, self.cfg.aircraft_obstacle_clearance_m
                    )
                    hdg_err = wrap_angle(des_hdg - state.heading)
                    app_alt = max(ground_z + 85.0, ground_here_pl + 45.0)
                    alt_err_i = app_alt - state.z
                    target_vz = clamp(0.32 * alt_err_i, -11.0, 9.0)
                    pitch_ff = math.asin(clamp(target_vz / max(horiz_speed, 28.0), -0.34, 0.30))
                    target_pitch = clamp(
                        pitch_ff + 0.015 * (target_vz - state.vz_mps) + 0.08 * abs(state.roll_rad),
                        -0.28,
                        0.24,
                    )
                    u_pitch = clamp(3.2 * (target_pitch - state.pitch_rad) - 0.65 * state.pitch_rate, -1.0, 1.0)
                    target_roll = clamp(-1.10 * hdg_err, -0.55, 0.55)
                    u_roll = clamp(3.0 * (target_roll - state.roll_rad) - 0.65 * state.roll_rate, -1.0, 1.0)
                    u_yaw = clamp(0.65 * hdg_err - 0.30 * state.yaw_rate, -0.75, 0.75)
                    des_spd = max(v_app + 4.0, 42.0)
                    u_throttle = 1.0 if alt_err_i > 15.0 else clamp(0.55 + 0.055 * (des_spd - horiz_speed), -0.45, 1.0)
                    return FlightCommand(
                        u_throttle=u_throttle,
                        u_pitch=u_pitch,
                        u_roll=u_roll,
                        u_yaw=u_yaw,
                        target_kmh=des_spd * 3.6,
                        target_alt_m=app_alt,
                        remaining_m=dist_iaf,
                        mode="LAND:IAF",
                        zone_warning=zw or zone_warn,
                        gear_toggle=gear_toggle,
                        strip_name=strip.name,
                    )

            if self._land_phase == "PLANE_FINAL":
                gear_toggle = self._step_gear(state, want_down=True, dt_s=dt_s)
                target_xte = _final_target_xte(strip, self._approach_dir, along_m)
                xte_err = xte_m - target_xte
                ga_along_gate = -60.0 if strip.name == "VERDANT_MEADOWS" else -95.0
                if (
                    along_m > ga_along_gate
                    and (
                        abs(xte_err) > 32.0
                        or state.z > ground_z + 55.0
                        or abs(wrap_angle(rwy_hdg - state.heading)) > 0.42
                    )
                ) or along_m > max(60.0, strip.length_m - 60.0):
                    self._land_phase = "PLANE_GO_AROUND"
                    self._go_around_s = 0.0
                    return FlightCommand(
                        u_throttle=1.0,
                        u_pitch=0.8,
                        u_roll=0.0,
                        u_yaw=0.0,
                        target_kmh=target_kmh,
                        target_alt_m=ground_z + 115.0,
                        remaining_m=strip.distance_to_point(state.x, state.y),
                        mode="GO_AROUND",
                        zone_warning=zone_warn,
                        strip_name=strip.name,
                    )

                if along_m >= flare_min_along and (state.z <= ground_z + 14.0 or state.num_contact_wheels > 0):
                    self._land_phase = "PLANE_FLARE"
                    return FlightCommand(
                        u_throttle=0.0,
                        u_pitch=0.25,
                        u_roll=0.0,
                        u_yaw=0.0,
                        target_kmh=105.0,
                        target_alt_m=ground_z,
                        remaining_m=max(0.0, td_along + 40.0 - along_m),
                        mode="LAND:FLARE",
                        zone_warning=zone_warn,
                        gear_toggle=gear_toggle,
                        strip_name=strip.name,
                    )

                intercept = clamp(-0.015 * xte_err, -0.42, 0.42)
                des_hdg = wrap_angle(rwy_hdg + intercept)
                hdg_err = wrap_angle(des_hdg - state.heading)
                dist_td = max(0.0, td_along - along_m)
                gs_alt = ground_z + clamp(dist_td * self._active_glideslope, 3.0, 175.0)
                if along_m < -120.0:
                    gs_alt = max(gs_alt, ground_here_pl + 18.0)
                target_vz = clamp(0.42 * (gs_alt - state.z), -12.0, 4.5)
                pitch_ff = math.asin(clamp(target_vz / max(horiz_speed, 28.0), -0.35, 0.32))
                target_pitch = clamp(
                    pitch_ff + 0.015 * (target_vz - state.vz_mps) + 0.06 * abs(state.roll_rad),
                    -0.28,
                    0.22,
                )
                u_pitch = clamp(3.2 * (target_pitch - state.pitch_rad) - 0.65 * state.pitch_rate, -1.0, 1.0)
                max_final_roll = 0.42 if abs(xte_err) > 20.0 else 0.35
                target_roll = clamp(-1.05 * hdg_err, -max_final_roll, max_final_roll)
                u_roll = clamp(3.0 * (target_roll - state.roll_rad) - 0.65 * state.roll_rate, -1.0, 1.0)
                u_yaw = clamp(0.95 * hdg_err - 0.025 * xte_err - 0.30 * state.yaw_rate, -0.75, 0.75)
                u_throttle = clamp(0.45 + 0.065 * (v_app - horiz_speed), -0.65, 1.0)
                return FlightCommand(
                    u_throttle=u_throttle,
                    u_pitch=u_pitch,
                    u_roll=u_roll,
                    u_yaw=u_yaw,
                    target_kmh=v_app * 3.6,
                    target_alt_m=gs_alt,
                    remaining_m=max(0.0, td_along - along_m),
                    mode="LAND:FINAL",
                    zone_warning=zone_warn,
                    gear_toggle=gear_toggle,
                    strip_name=strip.name,
                )

        # Takeoff sequence ONLY when genuinely on ground / just lifted off (never mid-air at 80m!)
        if self._land_phase in ("PLANE_ROLL", "PLANE_ROTATE", "PLANE_CLIMB") or (
            self._land_phase == ""
            and (
                state.num_contact_wheels > 0
                or (state.z <= ground_here_pl + 8.0 and horiz_speed < 30.0)
            )
        ):
            if self._land_phase not in ("PLANE_ROLL", "PLANE_ROTATE", "PLANE_CLIMB"):
                self._takeoff_strip, self._takeoff_dir = self._detect_takeoff_runway(state)
                if self._takeoff_strip is not None:
                    self._takeoff_heading = self._takeoff_strip.axis(self._takeoff_dir)[4]
                else:
                    self._takeoff_heading = state.heading
                self._takeoff_ground_z = state.z
                self._takeoff_aligned = False
                if self._takeoff_strip is None:
                    self._takeoff_aligned = True
                else:
                    _a0, xte0 = self._takeoff_strip.project(state.x, state.y, self._takeoff_dir)
                    rwy_err0 = wrap_angle(self._takeoff_heading - state.heading)
                    if abs(xte0) <= 10.0 and abs(rwy_err0) <= 0.18:
                        self._takeoff_aligned = True
                self._land_phase = "PLANE_ROLL"

            rwy_hdg = self._takeoff_heading if self._takeoff_heading is not None else state.heading
            strip_name_tk = ""
            xte_tk = 0.0
            if self._takeoff_strip is not None:
                _along_tk, xte_tk = self._takeoff_strip.project(state.x, state.y, self._takeoff_dir)
                rwy_hdg = self._takeoff_strip.axis(self._takeoff_dir)[4]
                strip_name_tk = self._takeoff_strip.name
            rwy_hdg_err = wrap_angle(rwy_hdg - state.heading)

            if self._land_phase == "PLANE_ROLL":
                if horiz_speed >= v_rotate:
                    self._land_phase = "PLANE_ROTATE"
                else:
                    if self._takeoff_strip is not None and not self._takeoff_aligned:
                        if abs(xte_tk) <= 8.0 and abs(rwy_hdg_err) <= 0.16:
                            self._takeoff_aligned = True
                        else:
                            des_hdg_algn = wrap_angle(rwy_hdg + clamp(-0.045 * xte_tk, -0.75, 0.75))
                            algn_err = wrap_angle(des_hdg_algn - state.heading)
                            u_roll = clamp(3.0 * (0.0 - state.roll_rad) - 0.60 * state.roll_rate, -1.0, 1.0)
                            u_yaw = clamp(2.2 * algn_err - 0.35 * state.yaw_rate, -1.0, 1.0)
                            taxi_thr = 0.42 if horiz_speed < 6.0 else (-0.75 if horiz_speed > 8.5 else 0.0)
                            return FlightCommand(
                                u_throttle=taxi_thr,
                                u_pitch=0.0,
                                u_roll=u_roll,
                                u_yaw=u_yaw,
                                target_kmh=24.0,
                                target_alt_m=self._takeoff_ground_z + 40.0,
                                remaining_m=remaining_m,
                                mode="TAKEOFF:ALGN",
                                zone_warning=zone_warn,
                                strip_name=strip_name_tk,
                            )
                    u_roll = clamp(3.0 * (0.0 - state.roll_rad) - 0.60 * state.roll_rate, -1.0, 1.0)
                    if self._takeoff_strip is not None:
                        des_hdg_roll = wrap_angle(rwy_hdg + clamp(-0.015 * xte_tk, -0.20, 0.20))
                        roll_err = wrap_angle(des_hdg_roll - state.heading)
                        u_yaw = clamp(1.3 * roll_err - 0.45 * state.yaw_rate, -0.75, 0.75)
                    else:
                        u_yaw = clamp(1.1 * rwy_hdg_err - 0.45 * state.yaw_rate, -0.75, 0.75)
                    return FlightCommand(
                        u_throttle=1.0,
                        u_pitch=0.0,
                        u_roll=u_roll,
                        u_yaw=u_yaw,
                        target_kmh=v_rotate * 3.6,
                        target_alt_m=self._takeoff_ground_z + 40.0,
                        remaining_m=remaining_m,
                        mode="TAKEOFF:ROLL",
                        zone_warning=zone_warn,
                        strip_name=strip_name_tk,
                    )

            if self._land_phase == "PLANE_ROTATE":
                if state.z >= self._takeoff_ground_z + 22.0 and state.num_contact_wheels == 0:
                    self._land_phase = "PLANE_CLIMB"
                else:
                    u_pitch = clamp(3.0 * (0.19 - state.pitch_rad) - 0.60 * state.pitch_rate, -1.0, 1.0)
                    airborne_rot = (state.z > self._takeoff_ground_z + 6.0) and (state.num_contact_wheels == 0)
                    target_roll = clamp(-0.85 * rwy_hdg_err, -0.25, 0.25) if airborne_rot else 0.0
                    u_roll = clamp(3.0 * (target_roll - state.roll_rad) - 0.60 * state.roll_rate, -1.0, 1.0)
                    if self._takeoff_strip is not None:
                        u_yaw = clamp(1.2 * rwy_hdg_err - 0.03 * xte_tk - 0.35 * state.yaw_rate, -0.75, 0.75)
                    else:
                        u_yaw = clamp(1.1 * rwy_hdg_err - 0.35 * state.yaw_rate, -0.75, 0.75)
                    return FlightCommand(
                        u_throttle=1.0,
                        u_pitch=u_pitch,
                        u_roll=u_roll,
                        u_yaw=u_yaw,
                        target_kmh=target_kmh,
                        target_alt_m=self._takeoff_ground_z + 40.0,
                        remaining_m=remaining_m,
                        mode="TAKEOFF:ROT",
                        zone_warning=zone_warn,
                        strip_name=strip_name_tk,
                    )

            if self._land_phase == "PLANE_CLIMB":
                gear_toggle = self._step_gear(state, want_down=False, dt_s=dt_s)
                if state.z >= self._takeoff_ground_z + 40.0 and horiz_speed >= 38.0:
                    self._land_phase = ""
                    self._takeoff_strip = None
                else:
                    u_pitch = clamp(3.0 * (0.15 - state.pitch_rad) - 0.60 * state.pitch_rate, -1.0, 1.0)
                    target_roll = clamp(-0.85 * rwy_hdg_err, -0.25, 0.25)
                    u_roll = clamp(3.0 * (target_roll - state.roll_rad) - 0.60 * state.roll_rate, -1.0, 1.0)
                    u_yaw = clamp(0.8 * rwy_hdg_err - 0.30 * state.yaw_rate, -0.70, 0.70)
                    return FlightCommand(
                        u_throttle=1.0,
                        u_pitch=u_pitch,
                        u_roll=u_roll,
                        u_yaw=u_yaw,
                        target_kmh=target_kmh,
                        target_alt_m=safe_alt,
                        remaining_m=remaining_m,
                        mode="TAKEOFF:CLMB",
                        zone_warning=zone_warn,
                        gear_toggle=gear_toggle,
                        strip_name=strip_name_tk,
                    )

        # Normal cruise: keep retractable gear stowed above 35m AGL
        gear_toggle = False
        if state.num_contact_wheels == 0 and state.z >= self._ground_z_near(state.x, state.y) + 35.0 and horiz_speed >= 38.0:
            gear_toggle = self._step_gear(state, want_down=False, dt_s=dt_s)

        # Orbit around arrived waypoint if auto-land is disabled or no strip found.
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

        # Altitude hold via pitch (with bank compensation + mid-air low-speed stall guard).
        target_vz = clamp(0.22 * alt_err, -10.0, 12.0)
        max_pitch_up = 0.06 if horiz_speed < 34.0 else 0.28
        target_pitch = clamp(
            0.03 + 0.024 * (target_vz - state.vz_mps) + 0.12 * abs(state.roll_rad),
            -0.24,
            max_pitch_up,
        )
        u_pitch = clamp(3.2 * (target_pitch - state.pitch_rad) - 0.65 * state.pitch_rate, -1.0, 1.0)

        # Bank-to-turn (+roll = right wing down -> turns right, so -heading_err).
        if horiz_speed < 34.0:
            max_roll = 0.28
        elif alt_err > 35.0:
            max_roll = 0.35
        elif alt_err > 15.0:
            max_roll = 0.45
        else:
            max_roll = 0.55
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
            u_throttle = clamp(0.75 + 0.06 * speed_err, 0.30, 1.0)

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
            gear_toggle=gear_toggle,
        )

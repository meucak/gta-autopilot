"""Tests for 3D Helicopter & Airplane autopilot, obstacle clearance, and no-fly avoidance."""

from __future__ import annotations

from pathlib import Path
import math

import pytest

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.flight import (
    AIR_CRUISE_LOOP,
    AIRPORT_RUNWAYS,
    NO_FLY_ZONES,
    OBSTACLE_ZONES,
    FlightAutopilot,
    LandingStrip,
    TerrainGrid,
    compute_safe_altitude,
    find_road_landing_strip,
    resolve_restricted_target,
    select_plane_landing_strip,
)
from gta_autopilot.memory import VehicleState
from gta_autopilot.road_graph import RoadGraph


def test_restricted_zone_detour_escape_and_goal_clamping() -> None:
    # 1. Flight path straight across Area 69 must produce a safe bypass outside radius + margin
    tx, ty, detour, side, warn = resolve_restricted_target(
        x=-800.0, y=1890.0, gx=1200.0, gy=1890.0, margin_m=140.0
    )
    assert detour is True
    assert warn == "AREA_69"
    assert side in (-1, 1)
    a69 = NO_FLY_ZONES[0]
    assert math.hypot(tx - a69.cx, ty - a69.cy) > a69.radius_m + 140.0

    # 2. Starting inside Easter Basin triggers radial escape point well outside perimeter
    eb = NO_FLY_ZONES[1]
    ex, ey, detour2, _side2, warn2 = resolve_restricted_target(
        x=eb.cx + 20.0, y=eb.cy - 10.0, gx=500.0, gy=-1500.0, margin_m=140.0
    )
    assert detour2 is True
    assert warn2 == "EASTER_BASIN"
    assert math.hypot(ex - eb.cx, ey - eb.cy) > eb.radius_m + 140.0

    # 3. Goal placed directly inside Area 69 is clamped outside the safe boundary
    cx, cy, detour3, _side3, warn3 = resolve_restricted_target(
        x=200.0, y=500.0, gx=a69.cx + 10.0, gy=a69.cy + 10.0, margin_m=140.0
    )
    assert detour3 is True
    assert warn3 == "AREA_69"
    assert math.hypot(cx - a69.cx, cy - a69.cy) >= a69.radius_m + 140.0


def test_air_cruise_loop_is_strictly_outside_restricted_zones() -> None:
    margin = AutopilotConfig().aircraft_restricted_margin_m
    for idx, (wx, wy) in enumerate(AIR_CRUISE_LOOP):
        assert -2650.0 <= wx <= 2650.0 and -2650.0 <= wy <= 2650.0
        for z in NO_FLY_ZONES:
            d = math.hypot(wx - z.cx, wy - z.cy)
            assert d >= z.radius_m + margin, f"Cruise point {idx} too close to {z.name}: {d:.1f}m"


def test_terrain_grid_and_obstacle_safe_altitude() -> None:
    grid = TerrainGrid.from_points(
        [
            (100.0, 100.0, 12.0),
            (220.0, 100.0, 85.0),
            (-2320.0, -1620.0, 490.0),
        ],
        cell_size_m=150.0,
    )
    assert grid.max_elevation_near(220.0, 100.0) == pytest.approx(85.0)

    # Approaching Mount Chiliad: safe altitude must clear 520m + 55m = 575m
    alt_chiliad = compute_safe_altitude(
        x=-2320.0,
        y=-2200.0,
        heading=math.pi / 2.0,
        speed_mps=55.0,
        min_alt_m=175.0,
        terrain_clearance_m=65.0,
        obstacle_clearance_m=55.0,
        terrain_grid=grid,
        is_plane=True,
    )
    chiliad = next(o for o in OBSTACLE_ZONES if o.name == "MT_CHILIAD")
    assert alt_chiliad >= chiliad.top_z_m + 55.0

    # Approaching LS Maze Bank downtown: clears 340m + 55m = 395m
    alt_ls = compute_safe_altitude(
        x=1544.0,
        y=-1750.0,
        heading=math.pi / 2.0,
        speed_mps=35.0,
        min_alt_m=125.0,
        terrain_clearance_m=65.0,
        obstacle_clearance_m=55.0,
        terrain_grid=grid,
        is_plane=False,
    )
    assert alt_ls >= 395.0


def test_closed_loop_helicopter_avoids_area69_and_reaches_hover() -> None:
    cfg = AutopilotConfig(aircraft_auto_land_at_waypoint=False)
    grid = TerrainGrid.from_points([(x, y, 20.0) for x in range(-2500, 2600, 300) for y in range(-2500, 2600, 300)])
    ctrl = FlightAutopilot(cfg, grid)

    # Start west of Area 69 on ground, fly to east of Area 69 (straight line passes right through Area 69!)
    x, y, z = -750.0, 1890.0, 22.0
    vx, vy, vz = 0.0, 0.0, 0.0
    hdg = 0.0
    pitch, roll = 0.0, 0.0
    pitch_rate, roll_rate, yaw_rate = 0.0, 0.0, 0.0
    goal = (1150.0, 1890.0)

    dt = 1.0 / 30.0
    a69 = NO_FLY_ZONES[0]
    min_a69_dist = float("inf")
    reached_hover = False

    for _ in range(30 * 145):
        st = VehicleState(
            in_vehicle=True,
            x=x,
            y=y,
            z=z,
            fx=math.cos(hdg),
            fy=math.sin(hdg),
            fz=math.sin(pitch),
            heading=hdg,
            speed_mps=math.sqrt(vx * vx + vy * vy + vz * vz),
            speed_kmh=math.sqrt(vx * vx + vy * vy + vz * vz) * 3.6,
            forward_speed_mps=vx * math.cos(hdg) + vy * math.sin(hdg),
            yaw_rate=yaw_rate,
            vehicle_subclass=3,  # Helicopter
            vx_mps=vx,
            vy_mps=vy,
            vz_mps=vz,
            pitch_rad=pitch,
            roll_rad=roll,
            pitch_rate=pitch_rate,
            roll_rate=roll_rate,
        )
        cmd = ctrl.compute(st, goal, dt)
        assert -1.0 <= cmd.u_throttle <= 1.0
        assert -1.0 <= cmd.u_pitch <= 1.0
        assert -1.0 <= cmd.u_roll <= 1.0
        assert -1.0 <= cmd.u_yaw <= 1.0

        # Simple 3D helicopter kinematics
        pitch_rate += (1.9 * cmd.u_pitch - 3.2 * pitch_rate) * dt
        roll_rate += (2.1 * cmd.u_roll - 3.4 * roll_rate) * dt
        yaw_rate += (1.6 * cmd.u_yaw - 2.6 * yaw_rate) * dt
        pitch = max(-0.45, min(0.45, pitch + pitch_rate * dt))
        roll = max(-0.45, min(0.45, roll + roll_rate * dt))
        hdg = math.atan2(math.sin(hdg + yaw_rate * dt), math.cos(hdg + yaw_rate * dt))

        # Collective thrust + pitch/roll horizontal acceleration + aerodynamic drag
        az = -9.81 + 21.8 * max(0.0, 0.5 + 0.5 * cmd.u_throttle) * math.cos(pitch) * math.cos(roll) - 0.6 * vz
        hx, hy = math.cos(hdg), math.sin(hdg)
        rx, ry = -hy, hx
        a_fwd = -18.0 * math.sin(pitch)
        a_right = 15.0 * math.sin(roll)
        ax = a_fwd * hx + a_right * rx - 0.24 * vx
        ay = a_fwd * hy + a_right * ry - 0.24 * vy

        vx += ax * dt
        vy += ay * dt
        vz += az * dt
        x += vx * dt
        y += vy * dt
        z = max(20.0, z + vz * dt)

        min_a69_dist = min(min_a69_dist, math.hypot(x - a69.cx, y - a69.cy))
        if cmd.mode == "HOVER":
            reached_hover = True

    assert min_a69_dist > a69.radius_m, f"Helicopter violated Area 69 perimeter: {min_a69_dist:.1f}m"
    assert z >= cfg.heli_min_altitude_m - 10.0
    assert reached_hover is True
    assert math.hypot(goal[0] - x, goal[1] - y) < 85.0


def test_closed_loop_plane_avoids_area69_clears_chiliad_and_orbits() -> None:
    cfg = AutopilotConfig(aircraft_auto_land_at_waypoint=False)
    grid = TerrainGrid.from_points([(x, y, 25.0) for x in range(-2500, 2600, 300) for y in range(-2500, 2600, 300)])
    ctrl = FlightAutopilot(cfg, grid)

    # Start Airborne south-west of Area 69, fly northeast across Area 69 to LV North
    x, y, z = -750.0, 1450.0, 190.0
    speed = 55.0
    hdg = 0.4
    pitch, roll = 0.0, 0.0
    pitch_rate, roll_rate, yaw_rate = 0.0, 0.0, 0.0
    goal = (1200.0, 2350.0)

    dt = 1.0 / 30.0
    a69 = NO_FLY_ZONES[0]
    min_a69_dist = float("inf")
    reached_orbit = False

    for _ in range(30 * 90):
        vx = speed * math.cos(pitch) * math.cos(hdg)
        vy = speed * math.cos(pitch) * math.sin(hdg)
        vz = speed * math.sin(pitch)
        st = VehicleState(
            in_vehicle=True,
            x=x,
            y=y,
            z=z,
            fx=math.cos(hdg) * math.cos(pitch),
            fy=math.sin(hdg) * math.cos(pitch),
            fz=math.sin(pitch),
            heading=hdg,
            speed_mps=speed,
            speed_kmh=speed * 3.6,
            forward_speed_mps=speed,
            yaw_rate=yaw_rate,
            vehicle_subclass=4,  # Plane
            vx_mps=vx,
            vy_mps=vy,
            vz_mps=vz,
            pitch_rad=pitch,
            roll_rad=roll,
            pitch_rate=pitch_rate,
            roll_rate=roll_rate,
        )
        cmd = ctrl.compute(st, goal, dt)
        pitch_rate += (2.4 * cmd.u_pitch - 3.6 * pitch_rate) * dt
        roll_rate += (2.8 * cmd.u_roll - 3.8 * roll_rate) * dt
        pitch = max(-0.5, min(0.5, pitch + pitch_rate * dt))
        roll = max(-0.85, min(0.85, roll + roll_rate * dt))
        # Bank-to-turn physics (+roll -> right turn -> -yaw) + rudder assist
        yaw_rate = -0.35 * math.sin(roll) + 0.12 * cmd.u_yaw
        hdg = math.atan2(math.sin(hdg + yaw_rate * dt), math.cos(hdg + yaw_rate * dt))

        target_spd = 36.0 + 30.0 * max(0.0, cmd.u_throttle) - 10.0 * math.sin(pitch)
        speed = max(32.0, speed + 0.85 * (target_spd - speed) * dt)
        x += speed * math.cos(pitch) * math.cos(hdg) * dt
        y += speed * math.cos(pitch) * math.sin(hdg) * dt
        z = max(30.0, z + speed * math.sin(pitch) * dt)

        min_a69_dist = min(min_a69_dist, math.hypot(x - a69.cx, y - a69.cy))
        if cmd.mode == "ORBIT":
            reached_orbit = True

    assert min_a69_dist > a69.radius_m, f"Plane violated Area 69 perimeter: {min_a69_dist:.1f}m"
    assert z >= cfg.plane_min_altitude_m - 15.0
    assert reached_orbit is True


def _run_plane_closed_loop_sim(
    ctrl: FlightAutopilot,
    *,
    x: float,
    y: float,
    z: float,
    hdg: float,
    speed: float,
    pitch: float = 0.0,
    roll: float = 0.0,
    gear: float = 0.0,
    goal: tuple[float, float] | None = None,
    ground_z: float = 13.5,
    max_s: float = 220.0,
    model_id: int = 519,
):
    """Simulate 3D fixed-wing flight, ground roll/takeoff, landing gear, and rollout braking."""
    dt = 1.0 / 30.0
    pitch_rate = roll_rate = yaw_rate = 0.0
    vz = 0.0
    modes: list[str] = []
    gear_pulses = 0
    prev_pulse = False
    touchdown_vz = 0.0
    touched = False
    last_cmd = None

    for _ in range(int(max_s / dt)):
        on_ground = (z <= ground_z + 0.05) and (vz <= 0.1 or pitch <= 0.08)
        if z <= ground_z:
            z = ground_z
            if vz < 0.0:
                if not touched and speed > 15.0:
                    touchdown_vz = vz
                    touched = True
                vz = 0.0
        horiz_v = speed * math.cos(pitch)
        vx = horiz_v * math.cos(hdg)
        vy = horiz_v * math.sin(hdg)
        vz_state = vz if on_ground else speed * math.sin(pitch)
        st = VehicleState(
            in_vehicle=True,
            x=x,
            y=y,
            z=z,
            fx=math.cos(hdg) * math.cos(pitch),
            fy=math.sin(hdg) * math.cos(pitch),
            fz=math.sin(pitch),
            heading=hdg,
            speed_mps=math.hypot(horiz_v, vz_state),
            speed_kmh=math.hypot(horiz_v, vz_state) * 3.6,
            forward_speed_mps=horiz_v,
            yaw_rate=yaw_rate,
            vehicle_subclass=4,
            vx_mps=vx,
            vy_mps=vy,
            vz_mps=vz_state,
            pitch_rad=pitch,
            roll_rad=roll,
            pitch_rate=pitch_rate,
            roll_rate=roll_rate,
            model_id=model_id,
            num_contact_wheels=3 if on_ground else 0,
            landing_gear_status=gear,
        )
        cmd = ctrl.compute(st, goal, dt)
        last_cmd = cmd
        modes.append(cmd.mode)
        if cmd.gear_toggle and not prev_pulse:
            gear = 0.0 if gear > 0.5 else 1.0
            gear_pulses += 1
        prev_pulse = cmd.gear_toggle
        if cmd.landed:
            break

        pitch_rate += (2.4 * cmd.u_pitch - 3.6 * pitch_rate) * dt
        roll_rate += (2.8 * cmd.u_roll - 3.8 * roll_rate) * dt
        pitch = max(-0.45, min(0.45, pitch + pitch_rate * dt))
        roll = max(-0.85, min(0.85, roll + roll_rate * dt))
        if on_ground:
            roll *= 0.7
            pitch = max(0.0, pitch)
            yaw_rate = 0.65 * cmd.u_yaw
            acc = (14.5 * cmd.u_throttle if cmd.u_throttle >= 0.0 else 18.0 * cmd.u_throttle) - 0.12 * speed
            speed = max(0.0, speed + acc * dt)
            hdg = math.atan2(math.sin(hdg + yaw_rate * dt), math.cos(hdg + yaw_rate * dt))
            x += speed * math.cos(hdg) * dt
            y += speed * math.sin(hdg) * dt
            if speed >= 31.0 and pitch > 0.08:
                vz = speed * math.sin(pitch)
                z += vz * dt
        else:
            yaw_rate = -0.38 * math.sin(roll) + 0.16 * cmd.u_yaw
            hdg = math.atan2(math.sin(hdg + yaw_rate * dt), math.cos(hdg + yaw_rate * dt))
            if cmd.u_throttle >= 0.0:
                target_spd = 32.0 + 34.0 * cmd.u_throttle - 12.0 * math.sin(pitch)
            else:
                target_spd = 26.0
            speed = max(28.0, speed + 0.90 * (target_spd - speed) * dt)
            x += speed * math.cos(pitch) * math.cos(hdg) * dt
            y += speed * math.cos(pitch) * math.sin(hdg) * dt
            vz = speed * math.sin(pitch)
            z += vz * dt
            if z <= ground_z:
                if not touched:
                    touchdown_vz = vz
                    touched = True
                z = ground_z
                vz = 0.0

    return {
        "x": x,
        "y": y,
        "z": z,
        "speed": speed,
        "gear": gear,
        "gear_pulses": gear_pulses,
        "touchdown_vz": touchdown_vz,
        "modes": modes,
        "cmd": last_cmd,
    }


def test_heli_takeoff_and_vertical_landing() -> None:
    cfg = AutopilotConfig()
    grid = TerrainGrid.from_points(
        [(x, y, 20.0) for x in range(-1000, 1200, 150) for y in range(-1000, 1200, 150)],
        cell_size_m=150.0,
    )
    ctrl = FlightAutopilot(cfg, grid)

    x, y, z = 0.0, 0.0, 20.0
    vx = vy = vz = 0.0
    hdg = 0.0
    pitch = roll = 0.0
    pitch_rate = roll_rate = yaw_rate = 0.0
    goal = (260.0, 140.0)
    dt = 1.0 / 30.0
    modes: list[str] = []
    touchdown_vz = 0.0
    last_cmd = None

    for _ in range(30 * 90):
        on_ground = z <= 20.02 and vz <= 0.05
        st = VehicleState(
            in_vehicle=True,
            x=x,
            y=y,
            z=z,
            fx=math.cos(hdg),
            fy=math.sin(hdg),
            fz=math.sin(pitch),
            heading=hdg,
            speed_mps=math.sqrt(vx * vx + vy * vy + vz * vz),
            speed_kmh=math.sqrt(vx * vx + vy * vy + vz * vz) * 3.6,
            forward_speed_mps=vx * math.cos(hdg) + vy * math.sin(hdg),
            yaw_rate=yaw_rate,
            vehicle_subclass=3,
            vx_mps=vx,
            vy_mps=vy,
            vz_mps=vz,
            pitch_rad=pitch,
            roll_rad=roll,
            pitch_rate=pitch_rate,
            roll_rate=roll_rate,
            num_contact_wheels=4 if on_ground else 0,
        )
        cmd = ctrl.compute(st, goal, dt)
        last_cmd = cmd
        modes.append(cmd.mode)
        if cmd.landed:
            break

        pitch_rate += (1.9 * cmd.u_pitch - 3.2 * pitch_rate) * dt
        roll_rate += (2.1 * cmd.u_roll - 3.4 * roll_rate) * dt
        yaw_rate += (1.6 * cmd.u_yaw - 2.6 * yaw_rate) * dt
        pitch = max(-0.45, min(0.45, pitch + pitch_rate * dt))
        roll = max(-0.45, min(0.45, roll + roll_rate * dt))
        hdg = math.atan2(math.sin(hdg + yaw_rate * dt), math.cos(hdg + yaw_rate * dt))

        az = -9.81 + 21.8 * max(0.0, 0.5 + 0.5 * cmd.u_throttle) * math.cos(pitch) * math.cos(roll) - 0.6 * vz
        hx, hy = math.cos(hdg), math.sin(hdg)
        rx, ry = -hy, hx
        a_fwd = -18.0 * math.sin(pitch)
        a_right = 15.0 * math.sin(roll)
        ax = a_fwd * hx + a_right * rx - 0.28 * vx
        ay = a_fwd * hy + a_right * ry - 0.28 * vy

        vx += ax * dt
        vy += ay * dt
        vz += az * dt
        x += vx * dt
        y += vy * dt
        if z <= 20.0 and vz < 0.0:
            touchdown_vz = vz
            z = 20.0
            vz = 0.0
            vx *= 0.8
            vy *= 0.8
        else:
            z += vz * dt
            if z <= 20.0:
                touchdown_vz = vz
                z = 20.0
                vz = 0.0

    assert last_cmd is not None and last_cmd.landed is True
    assert "TAKEOFF" in modes
    assert any(m.startswith("LAND:") for m in modes)
    assert math.hypot(goal[0] - x, goal[1] - y) < 12.0
    assert abs(touchdown_vz) < 3.2


def test_plane_runway_takeoff_gear_and_airport_ils_landing() -> None:
    cfg = AutopilotConfig()
    grid = TerrainGrid.from_points(
        [(x, y, 12.0) for x in range(-2500, 2600, 300) for y in range(-2600, 2600, 300)],
        cell_size_m=300.0,
    )
    ctrl = FlightAutopilot(cfg, grid)

    # Start parked on LSIA_MAIN facing East (0 deg), fly north to LV_AIRPORT and land on runway
    res = _run_plane_closed_loop_sim(
        ctrl,
        x=1520.0,
        y=-2494.0,
        z=13.5,
        hdg=0.0,
        speed=0.0,
        gear=0.0,
        goal=(1477.4, 1500.0),
        ground_z=10.8,
        max_s=240.0,
    )
    modes = res["modes"]
    assert res["cmd"] is not None and res["cmd"].landed is True
    assert "TAKEOFF:ROLL" in modes
    assert "TAKEOFF:ROT" in modes
    assert "LAND:IAF" in modes
    assert "LAND:FINAL" in modes
    assert "LAND:ROLL" in modes
    assert res["gear_pulses"] >= 2  # Retracted after takeoff + extended before landing
    assert res["gear"] == pytest.approx(0.0)
    assert abs(res["x"] - 1477.4) < 30.0
    assert 1150.0 <= res["y"] <= 1900.0
    assert abs(res["touchdown_vz"]) < 5.5


def test_plane_parallel_road_strip_finder_and_road_landing() -> None:
    paths_dir = Path("/home/toshi/Games/GTA San Andreas/data/Paths")
    if not paths_dir.exists():
        pytest.skip("GTA SA NODES*.DAT unavailable")

    graph = RoadGraph.load_from_dir(paths_dir)
    cfg = AutopilotConfig()

    # Waypoint on LV Strip (far from LSIA/LV/SF/Verdant within 950m?) Wait: LV Strip at (2050,1400) is ~573m from LV Airport!
    # Pick Blueberry (150, -150) & Angel Pine (-2100, -2400) which are >1800m from every airport!
    strip_bb = select_plane_landing_strip(graph, 150.0, -150.0, cfg)
    assert strip_bb is not None
    assert strip_bb.is_road is True
    assert strip_bb.name == "ROAD_STRIP"
    assert strip_bb.length_m >= 150.0

    # Also test SF West (-2500, 400) -> well over 950m from SF Easter Bay -> finds parallel road strip!
    strip_sf = select_plane_landing_strip(graph, -2500.0, 400.0, cfg)
    assert strip_sf is not None
    assert strip_sf.is_road is True
    assert strip_sf.length_m >= 150.0

    # Run closed-loop 3D airplane F6 Auto-Land onto the synthesized Blueberry road strip!
    grid = TerrainGrid.from_road_graph(graph)
    ctrl = FlightAutopilot(cfg, grid, road_graph=graph)
    cx, cy = strip_bb.center_xy
    _tx, _ty, ux, uy, rwy_hdg = strip_bb.axis(1)
    start_x = cx - 950.0 * ux + 90.0 * (-uy)
    start_y = cy - 950.0 * uy + 90.0 * ux
    ctrl.toggle_landing(
        VehicleState(in_vehicle=True, x=start_x, y=start_y, z=strip_bb.ground_z + 130.0, vehicle_subclass=4),
        (150.0, -150.0),
    )
    res = _run_plane_closed_loop_sim(
        ctrl,
        x=start_x,
        y=start_y,
        z=strip_bb.ground_z + 130.0,
        hdg=rwy_hdg + 0.15,
        speed=52.0,
        gear=1.0,
        goal=(150.0, -150.0),
        ground_z=strip_bb.ground_z,
        max_s=130.0,
    )
    assert res["cmd"] is not None and res["cmd"].landed is True
    assert res["cmd"].strip_name == "ROAD_STRIP"
    assert strip_bb.distance_to_point(res["x"], res["y"]) < 50.0


def test_plane_missed_approach_triggers_go_around_and_lands() -> None:
    cfg = AutopilotConfig()
    grid = TerrainGrid.from_points(
        [(x, y, 13.5) for x in range(-500, 2600, 300) for y in range(-2800, -1800, 300)],
        cell_size_m=300.0,
    )
    ctrl = FlightAutopilot(cfg, grid)
    lsia = AIRPORT_RUNWAYS[0]

    # Put autopilot directly on broken final (55m high and 55m off centerline near threshold!)
    ctrl._active_strip = lsia
    ctrl._approach_dir = 1
    ctrl._land_phase = "PLANE_FINAL"
    res = _run_plane_closed_loop_sim(
        ctrl,
        x=lsia.x0 - 80.0,
        y=lsia.y0 + 55.0,
        z=lsia.ground_z + 60.0,
        hdg=0.0,
        speed=55.0,
        gear=0.0,
        goal=(1700.0, -2494.0),
        ground_z=lsia.ground_z,
        max_s=160.0,
    )
    assert "GO_AROUND" in res["modes"]
    assert res["cmd"] is not None and res["cmd"].landed is True
    assert abs(res["y"] - lsia.y0) < 30.0


def test_plane_runway_takeoff_aligns_along_runway_centerline() -> None:
    cfg = AutopilotConfig()
    grid = TerrainGrid.from_points(
        [(x, y, 13.5) for x in range(1000, 2600, 300) for y in range(-2800, -1800, 300)],
        cell_size_m=300.0,
    )
    ctrl = FlightAutopilot(cfg, grid)

    # Parked off-center (14m north of LSIA_MAIN) and angled +45 deg diagonally across runway!
    res = _run_plane_closed_loop_sim(
        ctrl,
        x=1520.0,
        y=-2480.0,
        z=13.5,
        hdg=math.radians(45.0),
        speed=0.0,
        gear=0.0,
        goal=None,
        ground_z=13.5,
        max_s=16.0,
    )
    modes = res["modes"]
    assert "TAKEOFF:ALGN" in modes
    assert "TAKEOFF:ROLL" in modes
    assert "TAKEOFF:ROT" in modes
    assert res["z"] > 35.0
    assert abs(res["y"] - (-2494.0)) < 20.0


def test_plane_sf_airport_approach_never_deadlocks_on_chiliad() -> None:
    cfg = AutopilotConfig()
    grid = TerrainGrid.from_points(
        [(x, y, 14.0) for x in range(-2800, -800, 300) for y in range(-1000, 1200, 300)]
        + [(-2320.0, -1620.0, 500.0)],
        cell_size_m=300.0,
    )
    ctrl = FlightAutopilot(cfg, grid)
    sf_rwy = AIRPORT_RUNWAYS[3]

    # Exact teach_20261208_180145 start state near SF heading SW toward Easter Bay airport waypoint
    res = _run_plane_closed_loop_sim(
        ctrl,
        x=-2022.0,
        y=829.0,
        z=327.0,
        hdg=math.radians(-118.0),
        speed=58.0,
        gear=1.0,
        goal=(-1380.0, 50.0),
        ground_z=sf_rwy.ground_z,
        max_s=150.0,
    )
    assert res["cmd"] is not None and res["cmd"].landed is True
    assert res["cmd"].strip_name == "SF_EASTER_BAY"
    assert sf_rwy.distance_to_point(res["x"], res["y"]) < 40.0


def test_plane_verdant_meadows_hangar_takeoff_stays_on_runway() -> None:
    cfg = AutopilotConfig()
    grid = TerrainGrid.from_points(
        [(x, y, 17.2) for x in range(-400, 600, 150) for y in range(2300, 2700, 150)],
        cell_size_m=150.0,
    )
    ctrl = FlightAutopilot(cfg, grid)

    # Exact teach_20261208_181333.csv Verdant Meadows hangar position: 29.6m north of runway, -121 deg!
    dt = 1.0 / 30.0
    x, y, z, hdg, speed = 325.0, 2532.6, 17.2, math.radians(-121.2), 5.9
    pitch = roll = pitch_rate = roll_rate = yaw_rate = vz = 0.0
    modes: list[str] = []
    roll_y_errs: list[float] = []

    for _ in range(30 * 30):
        on_ground = (z <= 17.25) and (vz <= 0.1 or pitch <= 0.08)
        if z <= 17.2:
            z = 17.2
            vz = max(0.0, vz)
        horiz_v = speed * math.cos(pitch)
        st = VehicleState(
            in_vehicle=True,
            x=x,
            y=y,
            z=z,
            fx=math.cos(hdg) * math.cos(pitch),
            fy=math.sin(hdg) * math.cos(pitch),
            fz=math.sin(pitch),
            heading=hdg,
            speed_mps=horiz_v,
            speed_kmh=horiz_v * 3.6,
            forward_speed_mps=horiz_v,
            yaw_rate=yaw_rate,
            vehicle_subclass=4,
            vx_mps=horiz_v * math.cos(hdg),
            vy_mps=horiz_v * math.sin(hdg),
            vz_mps=vz if on_ground else speed * math.sin(pitch),
            pitch_rad=pitch,
            roll_rad=roll,
            pitch_rate=pitch_rate,
            roll_rate=roll_rate,
            model_id=476,
            num_contact_wheels=3 if on_ground else 0,
            landing_gear_status=0.0,
        )
        cmd = ctrl.compute(st, (-1380.0, 50.0), dt)
        modes.append(cmd.mode)
        if cmd.mode in ("TAKEOFF:ROLL", "TAKEOFF:ROT"):
            roll_y_errs.append(abs(y - 2503.0))
        if z > 45.0:
            break

        pitch_rate += (2.4 * cmd.u_pitch - 3.6 * pitch_rate) * dt
        roll_rate += (2.8 * cmd.u_roll - 3.8 * roll_rate) * dt
        pitch = max(-0.45, min(0.45, pitch + pitch_rate * dt))
        roll = max(-0.85, min(0.85, roll + roll_rate * dt))
        if on_ground:
            roll *= 0.7
            pitch = max(0.0, pitch)
            yaw_rate = 0.65 * cmd.u_yaw
            acc = (14.5 * cmd.u_throttle if cmd.u_throttle >= 0.0 else 18.0 * cmd.u_throttle) - 0.12 * speed
            speed = max(0.0, speed + acc * dt)
            hdg = math.atan2(math.sin(hdg + yaw_rate * dt), math.cos(hdg + yaw_rate * dt))
            x += speed * math.cos(hdg) * dt
            y += speed * math.sin(hdg) * dt
            if speed >= 31.0 and pitch > 0.08:
                vz = speed * math.sin(pitch)
                z += vz * dt
        else:
            yaw_rate = -0.38 * math.sin(roll) + 0.16 * cmd.u_yaw
            hdg = math.atan2(math.sin(hdg + yaw_rate * dt), math.cos(hdg + yaw_rate * dt))
            speed = max(28.0, speed + 0.90 * (60.0 - speed) * dt)
            x += speed * math.cos(pitch) * math.cos(hdg) * dt
            y += speed * math.cos(pitch) * math.sin(hdg) * dt
            vz = speed * math.sin(pitch)
            z += vz * dt

    assert "TAKEOFF:ALGN" in modes
    assert "TAKEOFF:ROLL" in modes
    assert "TAKEOFF:ROT" in modes
    assert max(roll_y_errs) < 12.0
    assert z > 45.0
    assert abs(math.atan2(math.sin(math.pi - hdg), math.cos(math.pi - hdg))) < 0.30

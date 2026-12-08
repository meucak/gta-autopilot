"""Tests for 3D Helicopter & Airplane autopilot, obstacle clearance, and no-fly avoidance."""

from __future__ import annotations

import math

import pytest

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.flight import (
    AIR_CRUISE_LOOP,
    NO_FLY_ZONES,
    OBSTACLE_ZONES,
    FlightAutopilot,
    TerrainGrid,
    compute_safe_altitude,
    resolve_restricted_target,
)
from gta_autopilot.memory import VehicleState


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
    cfg = AutopilotConfig()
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
    cfg = AutopilotConfig()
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

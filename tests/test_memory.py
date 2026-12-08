"""Tests for GTA SA 1.0 US memory layout decoders and process reader."""

from __future__ import annotations

import math
import os
import struct

import pytest

from gta_autopilot.memory import (
    ADDR_PLAYER_VEH,
    ADDR_RADAR_TRACES,
    ADDR_TARGET_BLIP_HANDLE,
    ADDR_VEHICLE_POOL,
    RADAR_TRACE_STRIDE,
    LinuxProcessMemory,
    MapWaypoint,
    NpcVehicle,
    VehicleState,
    find_gta_sa_pid,
    parse_matrix,
    parse_npc_vehicle,
    parse_radar_trace,
    parse_vehicle_state,
)


def test_parse_matrix_forward_and_position() -> None:
    buf = bytearray(0x40)
    # right (+0x00), forward (+0x10), up (+0x20), pos (+0x30)
    struct.pack_into("<3f", buf, 0x00, 0.0, -1.0, 0.0)
    struct.pack_into("<3f", buf, 0x10, 1.0, 0.0, 0.0)  # facing +X (east)
    struct.pack_into("<3f", buf, 0x20, 0.0, 0.0, 1.0)
    struct.pack_into("<3f", buf, 0x30, 2491.5, -1669.25, 13.5)

    fx, fy, fz, x, y, z = parse_matrix(bytes(buf))
    assert (fx, fy, fz) == pytest.approx((1.0, 0.0, 0.0))
    assert (x, y, z) == pytest.approx((2491.5, -1669.25, 13.5))


def test_parse_vehicle_state_from_buffers() -> None:
    mat = bytearray(0x40)
    # facing +Y (north, heading = pi/2)
    struct.pack_into("<3f", mat, 0x10, 0.0, 1.0, 0.0)
    struct.pack_into("<3f", mat, 0x30, 100.0, 200.0, 12.0)

    veh = bytearray(0x4B0)
    # MoveSpeed: 0.4 GTA units -> 0.4 * 50 = 20 m/s = 72 km/h along +Y
    struct.pack_into("<3f", veh, 0x44, 0.0, 0.4, 0.0)
    # TurnSpeed wz: 0.01 rad/tick -> 0.5 rad/s
    struct.pack_into("<3f", veh, 0x50, 0.0, 0.0, 0.01)
    struct.pack_into("<f", veh, 0x494, 0.15)
    struct.pack_into("<f", veh, 0x49C, 1.0)
    struct.pack_into("<f", veh, 0x4A0, 0.0)

    st = parse_vehicle_state(bytes(veh), bytes(mat))
    assert st.in_vehicle is True
    assert (st.x, st.y, st.z) == pytest.approx((100.0, 200.0, 12.0))
    assert st.heading == pytest.approx(math.pi / 2.0)
    assert st.speed_mps == pytest.approx(20.0)
    assert st.speed_kmh == pytest.approx(72.0)
    assert st.forward_speed_mps == pytest.approx(20.0)
    assert st.yaw_rate == pytest.approx(0.5)
    assert st.steer_angle == pytest.approx(0.15)
    assert st.gas_pedal == pytest.approx(1.0)
    assert st.brake_pedal == pytest.approx(0.0)
    assert st.is_bike is False

    veh_bike = bytearray(0x598)
    veh_bike[: len(veh)] = veh
    struct.pack_into("<I", veh_bike, 0x594, 9)
    st_bike = parse_vehicle_state(bytes(veh_bike), bytes(mat))
    assert st_bike.vehicle_subclass == 9
    assert st_bike.is_bike is True
    assert st_bike.is_aircraft is False

    # Helicopter (subclass 3) and Plane (subclass 4) with pitch/roll/model_id
    mat_air = bytearray(0x40)
    # Pitched up +30 deg around +X right vector: rx=1, fx=0, fy=cos(30), fz=sin(30)
    pitch = math.radians(30.0)
    struct.pack_into("<3f", mat_air, 0x00, 1.0, 0.0, 0.0)
    struct.pack_into("<3f", mat_air, 0x10, 0.0, math.cos(pitch), math.sin(pitch))
    struct.pack_into("<3f", mat_air, 0x20, 0.0, -math.sin(pitch), math.cos(pitch))
    struct.pack_into("<3f", mat_air, 0x30, -2640.0, 2520.0, 130.0)

    veh_heli = bytearray(0x598)
    veh_heli[: len(veh)] = veh
    struct.pack_into("<H", veh_heli, 0x22, 447)  # Seasparrow
    struct.pack_into("<3f", veh_heli, 0x44, 0.0, 0.5, 0.1)  # vz=5 m/s
    struct.pack_into("<I", veh_heli, 0x594, 3)
    st_heli = parse_vehicle_state(bytes(veh_heli), bytes(mat_air))
    assert st_heli.is_heli is True
    assert st_heli.is_plane is False
    assert st_heli.is_aircraft is True
    assert st_heli.model_id == 447
    assert st_heli.vz_mps == pytest.approx(5.0)
    assert st_heli.pitch_rad == pytest.approx(pitch, abs=1e-4)
    assert st_heli.roll_rad == pytest.approx(0.0, abs=1e-4)

    veh_plane = bytearray(0x9D0)
    veh_plane[: len(veh_heli)] = veh_heli
    struct.pack_into("<H", veh_plane, 0x22, 519)  # Shamal (heavy retractable gear)
    struct.pack_into("<I", veh_plane, 0x594, 4)
    veh_plane[0x960] = 3
    struct.pack_into("<f", veh_plane, 0x9CC, 1.0)
    st_plane = parse_vehicle_state(bytes(veh_plane), bytes(mat_air))
    assert st_plane.is_plane is True
    assert st_plane.is_heli is False
    assert st_plane.is_aircraft is True
    assert st_plane.model_id == 519
    assert st_plane.num_contact_wheels == 3
    assert st_plane.landing_gear_status == pytest.approx(1.0)
    assert st_plane.has_retractable_gear is True
    assert st_plane.is_heavy_plane is True


def test_parse_radar_trace_waypoint() -> None:
    trace = bytearray(RADAR_TRACE_STRIDE)
    struct.pack_into("<3f", trace, 0x08, 1520.0, -1430.0, 13.5)
    trace[0x24] = 41  # RADAR_SPRITE_WAYPOINT
    trace[0x25] = 3   # BLIP_COORD
    wp = parse_radar_trace(bytes(trace), handle=(0xD6 << 16) | 131)
    assert wp == MapWaypoint(active=True, x=1520.0, y=-1430.0, z=13.5)

    assert parse_radar_trace(bytes(trace), handle=0).active is False
    trace[0x25] = 0
    assert parse_radar_trace(bytes(trace), handle=(0xD6 << 16) | 131).active is False


def test_linux_process_memory_reads_own_process() -> None:
    # Verify process_vm_readv works cleanly against our own PID
    payload = struct.pack("<3dI", 123.5, -456.25, 78.0, 0xCAFEBABE)
    buf = (os.getpid(),)
    assert buf[0] > 0

    import ctypes
    raw = ctypes.create_string_buffer(payload, len(payload))
    addr = ctypes.addressof(raw)

    mem = LinuxProcessMemory(os.getpid())
    got = mem.read_bytes(addr, len(payload))
    assert got == payload
    assert mem.read_uint32(addr + 24) == 0xCAFEBABE


def test_find_gta_sa_pid_from_fake_proc(tmp_path) -> None:
    p1 = tmp_path / "101"
    p1.mkdir()
    (p1 / "cmdline").write_bytes(b"/usr/bin/bwrap\x00--args\x0081\x00gta_sa.exe\x00")
    p2 = tmp_path / "102"
    p2.mkdir()
    (p2 / "cmdline").write_bytes(b"c:\\windows\\system32\\steam.exe\x00/home/toshi/Games/GTA San Andreas/gta_sa.exe\x00")
    p3 = tmp_path / "202"
    p3.mkdir()
    (p3 / "cmdline").write_bytes(b"Z:\\home\\toshi\\Games\\GTA San Andreas\\gta_sa.exe\x00")

    assert find_gta_sa_pid(proc_root=tmp_path) == 202
    assert ADDR_PLAYER_VEH == 0xBA18FC
    assert ADDR_TARGET_BLIP_HANDLE == 0xBA6774
    assert ADDR_RADAR_TRACES == 0xBA86F0
    assert ADDR_VEHICLE_POOL == 0xB74494


def test_parse_npc_vehicle_from_buffers() -> None:
    mat = bytearray(0x40)
    struct.pack_into("<3f", mat, 0x10, 0.0, 1.0, 0.0)
    struct.pack_into("<3f", mat, 0x30, 510.0, 2400.0, 29.0)

    # 0x40-byte slice starting at CVehicle + 0x14 (model_id at +0x0E, m_vecMoveSpeed at +0x30)
    vslice = bytearray(0x40)
    struct.pack_into("<I", vslice, 0x00, 0x12345678)
    struct.pack_into("<H", vslice, 0x0E, 596)  # LSPD cruiser
    struct.pack_into("<3f", vslice, 0x30, 0.0, 0.25, 0.0)  # 45 km/h

    npc = parse_npc_vehicle(bytes(vslice), bytes(mat))
    assert npc == NpcVehicle(
        x=510.0,
        y=2400.0,
        z=29.0,
        fx=0.0,
        fy=1.0,
        speed_mps=pytest.approx(12.5),
        speed_kmh=pytest.approx(45.0),
        vx_mps=pytest.approx(0.0),
        vy_mps=pytest.approx(12.5),
        model_id=596,
    )
    assert npc.is_police is True


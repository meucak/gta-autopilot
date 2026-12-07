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
    RADAR_TRACE_STRIDE,
    LinuxProcessMemory,
    MapWaypoint,
    VehicleState,
    find_gta_sa_pid,
    parse_matrix,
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


def test_parse_radar_trace_waypoint() -> None:
    trace = bytearray(RADAR_TRACE_STRIDE)
    struct.pack_into("<3f", trace, 0x08, 1520.0, -1430.0, 13.5)
    trace[0x24] = 4  # BLIP_COORD
    wp = parse_radar_trace(bytes(trace), handle=(3 << 16) | 1)
    assert wp == MapWaypoint(active=True, x=1520.0, y=-1430.0, z=13.5)

    assert parse_radar_trace(bytes(trace), handle=0).active is False
    trace[0x24] = 0
    assert parse_radar_trace(bytes(trace), handle=(3 << 16) | 1).active is False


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
    (p1 / "cmdline").write_bytes(b"/usr/bin/python3\x00app.py\x00")
    p2 = tmp_path / "202"
    p2.mkdir()
    (p2 / "cmdline").write_bytes(b"Z:\\home\\toshi\\Games\\GTA San Andreas\\gta_sa.exe\x00")

    assert find_gta_sa_pid(proc_root=tmp_path) == 202
    assert ADDR_PLAYER_VEH == 0xBA18FC
    assert ADDR_TARGET_BLIP_HANDLE == 0xBA67F4
    assert ADDR_RADAR_TRACES == 0xBA86F0

"""GTA San Andreas 1.0 US process memory reader and binary struct decoders."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys
from typing import List, Optional, Tuple

# GTA San Andreas 1.0 US (Hoodlum) canonical addresses
ADDR_PLAYER_PED = 0xB6F5F0
ADDR_PLAYER_VEH = 0xBA18FC
ADDR_TARGET_BLIP_HANDLE = 0xBA6774
ADDR_RADAR_TRACES = 0xBA86F0
ADDR_PED_POOL = 0xB74490
ADDR_VEHICLE_POOL = 0xB74494

RADAR_TRACE_STRIDE = 0x28
MAX_RADAR_TRACES = 175
VEH_POOL_STRIDE = 0xA18
PED_POOL_STRIDE = 0x7C4
PED_OFFSET_TYPE = 0x598
PED_TYPE_COP = 6
PED_OFFSET_PLAYER_DATA = 0x480
WANTED_OFFSET_LEVEL = 0x2C
_POOL_HDR_STRUCT = struct.Struct("<IIii")

POLICE_VEHICLE_MODELS = frozenset({427, 432, 433, 490, 523, 528, 596, 597, 598, 599, 601})

VEH_OFFSET_MATRIX = 0x14
VEH_OFFSET_MODEL_ID = 0x22
VEH_OFFSET_MOVE_SPEED = 0x44
VEH_OFFSET_TURN_SPEED = 0x50
VEH_OFFSET_STEER_ANGLE = 0x494
VEH_OFFSET_GAS_PEDAL = 0x49C
VEH_OFFSET_BRAKE_PEDAL = 0x4A0
VEH_OFFSET_HEALTH = 0x4C0
VEH_OFFSET_SUBCLASS = 0x594
VEH_OFFSET_NUM_CONTACT_WHEELS = 0x960
PLANE_OFFSET_LANDING_GEAR = 0x9CC
VEH_READ_SIZE = 0x9D0
VEH_MIN_READ_SIZE = 0x4A8

RETRACTABLE_GEAR_PLANE_MODELS = frozenset({476, 519, 520, 553, 577, 592})
HEAVY_PLANE_MODELS = frozenset({519, 553, 577, 592})

MATRIX_SIZE = 0x40
_VEC3_STRUCT = struct.Struct("<3f")
_F32_STRUCT = struct.Struct("<f")
_U16_STRUCT = struct.Struct("<H")
_U32_STRUCT = struct.Struct("<I")
_I32_STRUCT = struct.Struct("<i")

GTA_SPEED_TO_MPS = 50.0
GTA_SPEED_TO_KMH = 180.0
GTA_PHYSICS_HZ = 50.0


@dataclass(frozen=True, slots=True)
class VehicleState:
    """Decoded instantaneous player vehicle telemetry."""

    in_vehicle: bool
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    fx: float = 1.0
    fy: float = 0.0
    fz: float = 0.0
    heading: float = 0.0
    speed_mps: float = 0.0
    speed_kmh: float = 0.0
    forward_speed_mps: float = 0.0
    yaw_rate: float = 0.0
    steer_angle: float = 0.0
    gas_pedal: float = 0.0
    brake_pedal: float = 0.0
    health: float = 1000.0
    vehicle_subclass: int = 0
    vx_mps: float = 0.0
    vy_mps: float = 0.0
    vz_mps: float = 0.0
    pitch_rad: float = 0.0
    roll_rad: float = 0.0
    pitch_rate: float = 0.0
    roll_rate: float = 0.0
    model_id: int = 0
    num_contact_wheels: int = 0
    landing_gear_status: float = 0.0

    @property
    def has_retractable_gear(self) -> bool:
        """True for airplanes with retractable landing gear."""
        return self.is_plane and (self.model_id in RETRACTABLE_GEAR_PLANE_MODELS or self.model_id == 0)

    @property
    def is_heavy_plane(self) -> bool:
        """True for large/jet airplanes requiring higher takeoff and approach speeds."""
        return self.is_plane and (self.model_id in HEAVY_PLANE_MODELS)

    @property
    def is_bike(self) -> bool:
        """True for motorcycles/quads/bicycles (GTA SA m_nVehicleSubClass 9 or 10)."""
        return self.vehicle_subclass in (9, 10)

    @property
    def is_heli(self) -> bool:
        """True for helicopters (GTA SA m_nVehicleSubClass 3 or 7)."""
        return self.vehicle_subclass in (3, 7)

    @property
    def is_plane(self) -> bool:
        """True for airplanes (GTA SA m_nVehicleSubClass 4 or 8)."""
        return self.vehicle_subclass in (4, 8)

    @property
    def is_aircraft(self) -> bool:
        """True for helicopters or airplanes."""
        return self.is_heli or self.is_plane

    @property
    def lateral_speed_mps(self) -> float:
        """Body-frame lateral velocity (+left, -right) in m/s."""
        f_norm = math.hypot(self.fx, self.fy)
        if f_norm <= 1e-6:
            return 0.0
        return (-self.vx_mps * self.fy + self.vy_mps * self.fx) / f_norm

    @property
    def slip_angle_rad(self) -> float:
        """Body-frame slip angle atan2(v_left, v_fwd) in radians (-left drift, +right drift)."""
        if self.forward_speed_mps <= 3.0:
            return 0.0
        return math.atan2(self.lateral_speed_mps, self.forward_speed_mps)


@dataclass(frozen=True, slots=True)
class MapWaypoint:
    """In-game ESC map target blip state."""

    active: bool
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass(frozen=True, slots=True)
class NpcVehicle:
    """Active NPC/traffic vehicle decoded from CVehicle Pool."""

    x: float
    y: float
    z: float
    fx: float
    fy: float
    speed_mps: float
    speed_kmh: float
    vx_mps: float = 0.0
    vy_mps: float = 0.0
    model_id: int = 0

    @property
    def is_police(self) -> bool:
        """True for law-enforcement vehicles (LSPD/SFPD/LVPD/HPV1000/FBI/Enforcer/SWAT/Tank)."""
        return self.model_id in POLICE_VEHICLE_MODELS


@dataclass(frozen=True, slots=True)
class NpcPed:
    """Active NPC pedestrian decoded from CPed Pool."""

    x: float
    y: float
    z: float
    ped_type: int = 0


def parse_matrix(buf: bytes) -> Tuple[float, float, float, float, float, float]:
    """Decode RenderWare CMatrix into (fx, fy, fz, x, y, z)."""
    if len(buf) < MATRIX_SIZE:
        raise ValueError(f"CMatrix buffer too short: {len(buf)}")
    fx, fy, fz = _VEC3_STRUCT.unpack_from(buf, 0x10)
    x, y, z = _VEC3_STRUCT.unpack_from(buf, 0x30)
    return fx, fy, fz, x, y, z


def parse_matrix_full(
    buf: bytes,
) -> Tuple[float, float, float, float, float, float, float, float, float, float, float, float]:
    """Decode RenderWare CMatrix into (rx, ry, rz, fx, fy, fz, ux, uy, uz, x, y, z)."""
    if len(buf) < MATRIX_SIZE:
        raise ValueError(f"CMatrix buffer too short: {len(buf)}")
    rx, ry, rz = _VEC3_STRUCT.unpack_from(buf, 0x00)
    fx, fy, fz = _VEC3_STRUCT.unpack_from(buf, 0x10)
    ux, uy, uz = _VEC3_STRUCT.unpack_from(buf, 0x20)
    x, y, z = _VEC3_STRUCT.unpack_from(buf, 0x30)
    return rx, ry, rz, fx, fy, fz, ux, uy, uz, x, y, z


def parse_vehicle_state(veh_buf: bytes, mat_buf: bytes) -> VehicleState:
    """Decode raw CVehicle and CMatrix byte buffers into VehicleState."""
    if len(veh_buf) < VEH_MIN_READ_SIZE:
        raise ValueError(f"CVehicle buffer too short: {len(veh_buf)}")
    rx, ry, rz, fx, fy, fz, ux, uy, uz, x, y, z = parse_matrix_full(mat_buf)
    vx, vy, vz = _VEC3_STRUCT.unpack_from(veh_buf, VEH_OFFSET_MOVE_SPEED)
    wx, wy, wz = _VEC3_STRUCT.unpack_from(veh_buf, VEH_OFFSET_TURN_SPEED)
    (steer_angle,) = _F32_STRUCT.unpack_from(veh_buf, VEH_OFFSET_STEER_ANGLE)
    (gas_pedal,) = _F32_STRUCT.unpack_from(veh_buf, VEH_OFFSET_GAS_PEDAL)
    (brake_pedal,) = _F32_STRUCT.unpack_from(veh_buf, VEH_OFFSET_BRAKE_PEDAL)
    health = (
        _F32_STRUCT.unpack_from(veh_buf, VEH_OFFSET_HEALTH)[0]
        if len(veh_buf) >= VEH_OFFSET_HEALTH + 4
        else 1000.0
    )
    vehicle_subclass = (
        _U32_STRUCT.unpack_from(veh_buf, VEH_OFFSET_SUBCLASS)[0]
        if len(veh_buf) >= VEH_OFFSET_SUBCLASS + 4
        else 0
    )
    model_id = (
        _U16_STRUCT.unpack_from(veh_buf, VEH_OFFSET_MODEL_ID)[0]
        if len(veh_buf) >= VEH_OFFSET_MODEL_ID + 2
        else 0
    )
    num_contact_wheels = (
        int(veh_buf[VEH_OFFSET_NUM_CONTACT_WHEELS])
        if len(veh_buf) >= VEH_OFFSET_NUM_CONTACT_WHEELS + 1
        else 0
    )
    landing_gear_status = 0.0
    if vehicle_subclass in (4, 8) and len(veh_buf) >= PLANE_OFFSET_LANDING_GEAR + 4:
        (raw_gear,) = _F32_STRUCT.unpack_from(veh_buf, PLANE_OFFSET_LANDING_GEAR)
        if math.isfinite(raw_gear):
            landing_gear_status = max(0.0, min(1.0, raw_gear))

    vals = (
        rx, ry, rz, fx, fy, fz, ux, uy, uz, x, y, z,
        vx, vy, vz, wx, wy, wz, steer_angle, gas_pedal, brake_pedal,
    )
    if not all(math.isfinite(v) for v in vals):
        return VehicleState(in_vehicle=False)

    heading = math.atan2(fy, fx)
    speed_raw = math.sqrt(vx * vx + vy * vy + vz * vz)
    speed_mps = speed_raw * GTA_SPEED_TO_MPS
    speed_kmh = speed_raw * GTA_SPEED_TO_KMH

    f_norm = math.hypot(fx, fy)
    if f_norm > 1e-6:
        forward_speed_mps = ((vx * fx + vy * fy) / f_norm) * GTA_SPEED_TO_MPS
    else:
        forward_speed_mps = speed_mps

    pitch_rad = math.asin(max(-1.0, min(1.0, fz)))
    roll_rad = math.atan2(-rz, uz) if (abs(rz) > 1e-9 or abs(uz) > 1e-9) else 0.0
    pitch_rate = (wx * rx + wy * ry + wz * rz) * GTA_PHYSICS_HZ
    roll_rate = (wx * fx + wy * fy + wz * fz) * GTA_PHYSICS_HZ

    return VehicleState(
        in_vehicle=True,
        x=x,
        y=y,
        z=z,
        fx=fx,
        fy=fy,
        fz=fz,
        heading=heading,
        speed_mps=speed_mps,
        speed_kmh=speed_kmh,
        forward_speed_mps=forward_speed_mps,
        yaw_rate=wz * GTA_PHYSICS_HZ,
        steer_angle=steer_angle,
        gas_pedal=gas_pedal,
        brake_pedal=brake_pedal,
        health=health if math.isfinite(health) else 1000.0,
        vehicle_subclass=vehicle_subclass,
        vx_mps=vx * GTA_SPEED_TO_MPS,
        vy_mps=vy * GTA_SPEED_TO_MPS,
        vz_mps=vz * GTA_SPEED_TO_MPS,
        pitch_rad=pitch_rad,
        roll_rad=roll_rad,
        pitch_rate=pitch_rate,
        roll_rate=roll_rate,
        model_id=model_id,
        num_contact_wheels=num_contact_wheels,
        landing_gear_status=landing_gear_status,
    )


def parse_radar_trace(trace_buf: bytes, handle: int) -> MapWaypoint:
    """Decode tRadarTrace entry for target waypoint blip."""
    if handle == 0 or len(trace_buf) < RADAR_TRACE_STRIDE:
        return MapWaypoint(active=False)
    sprite = trace_buf[0x24]
    blip_type = trace_buf[0x25]
    if blip_type == 0 or (sprite != 41 and blip_type not in (3, 4)):
        return MapWaypoint(active=False)
    x, y, z = _VEC3_STRUCT.unpack_from(trace_buf, 0x08)
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return MapWaypoint(active=False)
    return MapWaypoint(active=True, x=x, y=y, z=z)


def parse_npc_vehicle(vslice_from_0x14: bytes, mat_buf: bytes) -> Optional[NpcVehicle]:
    """Decode a 0x40-byte CVehicle slice starting at +0x14 and its CMatrix."""
    if len(vslice_from_0x14) < 0x40 or len(mat_buf) < MATRIX_SIZE:
        return None
    fx, fy, _fz, x, y, z = parse_matrix(mat_buf)
    vx, vy, vz = _VEC3_STRUCT.unpack_from(vslice_from_0x14, VEH_OFFSET_MOVE_SPEED - VEH_OFFSET_MATRIX)
    model_id = _U16_STRUCT.unpack_from(vslice_from_0x14, VEH_OFFSET_MODEL_ID - VEH_OFFSET_MATRIX)[0]
    if not all(math.isfinite(v) for v in (fx, fy, x, y, z, vx, vy, vz)):
        return None
    speed_raw = math.sqrt(vx * vx + vy * vy + vz * vz)
    return NpcVehicle(
        x=x,
        y=y,
        z=z,
        fx=fx,
        fy=fy,
        speed_mps=speed_raw * GTA_SPEED_TO_MPS,
        speed_kmh=speed_raw * GTA_SPEED_TO_KMH,
        vx_mps=vx * GTA_SPEED_TO_MPS,
        vy_mps=vy * GTA_SPEED_TO_MPS,
        model_id=model_id,
    )


class _Iovec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]


if sys.platform != "win32":
    _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
    _PROCESS_VM_READV = _LIBC.process_vm_readv
    _PROCESS_VM_READV.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(_Iovec),
        ctypes.c_ulong,
        ctypes.POINTER(_Iovec),
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    _PROCESS_VM_READV.restype = ctypes.c_ssize_t
else:
    _LIBC = None
    _PROCESS_VM_READV = None


class ProcessReadError(OSError):
    """Raised when reading target process memory fails."""


class LinuxProcessMemory:
    """Low-overhead Linux process memory reader using process_vm_readv."""

    def __init__(self, pid: int) -> None:
        self.pid = int(pid)
        self._mem_file = None

    def read_bytes(self, address: int, size: int) -> bytes:
        """Read exact byte count from target virtual address."""
        if address <= 0 or size <= 0:
            raise ProcessReadError(f"Invalid read request addr=0x{address:x} size={size}")

        buf = ctypes.create_string_buffer(size)
        local_iov = _Iovec(ctypes.addressof(buf), size)
        remote_iov = _Iovec(ctypes.c_void_p(address), size)

        nread = _PROCESS_VM_READV(
            self.pid,
            ctypes.byref(local_iov),
            1,
            ctypes.byref(remote_iov),
            1,
            0,
        )
        if nread == size:
            return buf.raw

        # Fallback to /proc/<pid>/mem when process_vm_readv returns partial/EPERM
        try:
            if self._mem_file is None:
                self._mem_file = open(f"/proc/{self.pid}/mem", "rb", buffering=0)
            self._mem_file.seek(address)
            data = self._mem_file.read(size)
            if len(data) != size:
                raise ProcessReadError(
                    f"Short /proc/{self.pid}/mem read at 0x{address:x}: {len(data)}/{size}"
                )
            return data
        except OSError as exc:
            raise ProcessReadError(
                f"Failed reading pid={self.pid} addr=0x{address:x}: {exc}"
            ) from exc

    def read_uint32(self, address: int) -> int:
        return _U32_STRUCT.unpack(self.read_bytes(address, 4))[0]

    def read_int32(self, address: int) -> int:
        return _I32_STRUCT.unpack(self.read_bytes(address, 4))[0]

    def close(self) -> None:
        if self._mem_file is not None:
            try:
                self._mem_file.close()
            finally:
                self._mem_file = None


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_uint32),
        ("cntUsage", ctypes.c_uint32),
        ("th32ProcessID", ctypes.c_uint32),
        ("th32DefaultHeapID", ctypes.c_void_p),
        ("th32ModuleID", ctypes.c_uint32),
        ("cntThreads", ctypes.c_uint32),
        ("th32ParentProcessID", ctypes.c_uint32),
        ("pcPriClassBase", ctypes.c_int32),
        ("dwFlags", ctypes.c_uint32),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


class WindowsProcessMemory:
    """Low-overhead Windows process memory reader using ReadProcessMemory."""

    PROCESS_VM_READ = 0x0010
    PROCESS_QUERY_INFORMATION = 0x0400

    def __init__(self, pid: int, kernel32: Optional[object] = None) -> None:
        self.pid = int(pid)
        if kernel32 is None:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.ReadProcessMemory.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            k32.ReadProcessMemory.restype = ctypes.c_int
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            k32.CloseHandle.restype = ctypes.c_int
            self._k32 = k32
        else:
            self._k32 = kernel32

        access = self.PROCESS_VM_READ | self.PROCESS_QUERY_INFORMATION
        handle = self._k32.OpenProcess(access, 0, self.pid)
        if not handle:
            raise ProcessReadError(f"OpenProcess failed for pid={self.pid}")
        self._handle = handle

    def read_bytes(self, address: int, size: int) -> bytes:
        """Read exact byte count from target virtual address via ReadProcessMemory."""
        if address <= 0 or size <= 0:
            raise ProcessReadError(f"Invalid read request addr=0x{address:x} size={size}")
        if not self._handle:
            raise ProcessReadError(f"Process handle closed for pid={self.pid}")

        buf = ctypes.create_string_buffer(size)
        bytes_read = ctypes.c_size_t(0)
        ok = self._k32.ReadProcessMemory(
            self._handle,
            ctypes.c_void_p(address),
            buf,
            size,
            ctypes.byref(bytes_read),
        )
        if not ok or bytes_read.value != size:
            raise ProcessReadError(
                f"ReadProcessMemory failed pid={self.pid} addr=0x{address:x}: {bytes_read.value}/{size}"
            )
        return buf.raw

    def read_uint32(self, address: int) -> int:
        return _U32_STRUCT.unpack(self.read_bytes(address, 4))[0]

    def read_int32(self, address: int) -> int:
        return _I32_STRUCT.unpack(self.read_bytes(address, 4))[0]

    def close(self) -> None:
        if self._handle:
            try:
                self._k32.CloseHandle(self._handle)
            finally:
                self._handle = None


def find_gta_sa_pid_windows() -> Optional[int]:
    """Scan running Windows processes for gta_sa.exe using Toolhelp32."""
    if sys.platform != "win32":
        return None
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    TH32CS_SNAPPROCESS = 0x00000002
    k32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    k32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32FirstW.restype = ctypes.c_int
    k32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32NextW.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int

    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:
        return None
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if not k32.Process32FirstW(snap, ctypes.byref(entry)):
            return None
        while True:
            if entry.szExeFile.lower() == "gta_sa.exe":
                return int(entry.th32ProcessID)
            if not k32.Process32NextW(snap, ctypes.byref(entry)):
                break
        return None
    finally:
        k32.CloseHandle(snap)


def find_gta_sa_exe_dir_windows(pid: Optional[int] = None) -> Optional[Path]:
    """Return running gta_sa.exe install folder on Windows via QueryFullProcessImageNameW."""
    if sys.platform != "win32":
        return None
    target_pid = pid if pid is not None else find_gta_sa_pid_windows()
    if target_pid is None:
        return None
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.QueryFullProcessImageNameW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_wchar_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    k32.QueryFullProcessImageNameW.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int

    handle = k32.OpenProcess(0x1000, 0, int(target_pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        size = ctypes.c_uint32(512)
        buf = ctypes.create_unicode_buffer(512)
        if not k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return None
        return Path(buf.value).parent
    finally:
        k32.CloseHandle(handle)


def find_gta_sa_pid(proc_root: Path = Path("/proc")) -> Optional[int]:
    """Find running gta_sa.exe PID on Windows or Linux/Wine."""
    if sys.platform == "win32":
        return find_gta_sa_pid_windows()
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        cmdline_path = entry / "cmdline"
        try:
            raw = cmdline_path.read_bytes()
        except OSError:
            continue
        parts = [p for p in raw.split(b"\x00") if p]
        if not parts:
            continue
        exe = parts[0].decode("utf-8", errors="ignore").strip().strip('"').strip("'").lower()
        exe_norm = exe.replace("\\", "/")
        if exe_norm == "gta_sa.exe" or exe_norm.endswith("/gta_sa.exe"):
            return int(entry.name)
    return None


class GtaMemoryReader:
    """High-level resilient GTA SA 1.0 US telemetry & waypoint reader."""

    def __init__(self, pid: Optional[int] = None) -> None:
        self._pid: Optional[int] = pid
        if pid:
            self._mem = WindowsProcessMemory(pid) if sys.platform == "win32" else LinuxProcessMemory(pid)
        else:
            self._mem = None
        self._last_player_veh_ptr: int = 0

    @property
    def pid(self) -> Optional[int]:
        return self._pid

    def ensure_attached(self) -> bool:
        """Attach to gta_sa.exe if not attached yet."""
        if self._mem is not None:
            return True
        pid = find_gta_sa_pid()
        if pid is None:
            return False
        self._pid = pid
        self._mem = WindowsProcessMemory(pid) if sys.platform == "win32" else LinuxProcessMemory(pid)
        return True

    def detach(self) -> None:
        if self._mem is not None:
            self._mem.close()
            self._mem = None
        self._pid = None

    def read_vehicle_state(self) -> VehicleState:
        """Read current player vehicle state; returns in_vehicle=False on foot or error."""
        if not self.ensure_attached() or self._mem is None:
            return VehicleState(in_vehicle=False)
        try:
            veh_ptr = self._mem.read_uint32(ADDR_PLAYER_VEH)
            self._last_player_veh_ptr = veh_ptr
            if veh_ptr < 0x10000:
                return VehicleState(in_vehicle=False)
            veh_buf = self._mem.read_bytes(veh_ptr, VEH_READ_SIZE)
            mat_ptr = _U32_STRUCT.unpack_from(veh_buf, VEH_OFFSET_MATRIX)[0]
            if mat_ptr < 0x10000:
                return VehicleState(in_vehicle=False)
            mat_buf = self._mem.read_bytes(mat_ptr, MATRIX_SIZE)
            return parse_vehicle_state(veh_buf, mat_buf)
        except ProcessReadError:
            self.detach()
            return VehicleState(in_vehicle=False)

    def read_map_waypoint(self) -> MapWaypoint:
        """Read active ESC map target blip if set."""
        if not self.ensure_attached() or self._mem is None:
            return MapWaypoint(active=False)
        try:
            handle = self._mem.read_int32(ADDR_TARGET_BLIP_HANDLE)
            if handle == 0:
                return MapWaypoint(active=False)
            idx = handle & 0xFFFF
            if idx >= MAX_RADAR_TRACES:
                return MapWaypoint(active=False)
            trace_addr = ADDR_RADAR_TRACES + idx * RADAR_TRACE_STRIDE
            trace_buf = self._mem.read_bytes(trace_addr, RADAR_TRACE_STRIDE)
            return parse_radar_trace(trace_buf, handle)
        except ProcessReadError:
            self.detach()
            return MapWaypoint(active=False)

    def read_nearby_vehicles(
        self,
        player: VehicleState,
        max_dist_m: float = 90.0,
        max_dz_m: float = 6.0,
    ) -> List[NpcVehicle]:
        """Read nearby active NPC vehicles from GTA SA CVehicle Pool."""
        if not player.in_vehicle or not self.ensure_attached() or self._mem is None:
            return []
        try:
            pool_ptr = self._mem.read_uint32(ADDR_VEHICLE_POOL)
            if pool_ptr < 0x10000:
                return []
            p_objs, p_map, size, _first_free = _POOL_HDR_STRUCT.unpack(
                self._mem.read_bytes(pool_ptr, _POOL_HDR_STRUCT.size)
            )
            if p_objs < 0x10000 or p_map < 0x10000 or size <= 0 or size > 256:
                return []
            bmap = self._mem.read_bytes(p_map, size)
            player_ptr = self._last_player_veh_ptr
            max_dist_sq = max_dist_m * max_dist_m
            out: List[NpcVehicle] = []

            for i in range(size):
                if (bmap[i] & 0x80) != 0:
                    continue
                vptr = p_objs + i * VEH_POOL_STRIDE
                if vptr == player_ptr:
                    continue
                try:
                    vslice = self._mem.read_bytes(vptr + VEH_OFFSET_MATRIX, 0x40)
                    mat_ptr = _U32_STRUCT.unpack_from(vslice, 0)[0]
                    if mat_ptr < 0x10000:
                        continue
                    mat_buf = self._mem.read_bytes(mat_ptr, MATRIX_SIZE)
                except ProcessReadError:
                    continue
                npc = parse_npc_vehicle(vslice, mat_buf)
                if npc is None:
                    continue
                if abs(npc.z - player.z) > max_dz_m:
                    continue
                dx = npc.x - player.x
                dy = npc.y - player.y
                if dx * dx + dy * dy <= max_dist_sq:
                    out.append(npc)
            return out
        except ProcessReadError:
            self.detach()
            return []

    def read_wanted_level(self) -> int:
        """Read player's current wanted level (0..6) safely."""
        if not self.ensure_attached() or self._mem is None:
            return 0
        try:
            ped_ptr = self._mem.read_uint32(ADDR_PLAYER_PED)
            if ped_ptr < 0x10000:
                return 0
            pdata_ptr = self._mem.read_uint32(ped_ptr + PED_OFFSET_PLAYER_DATA)
            if pdata_ptr < 0x10000:
                return 0
            wanted_ptr = self._mem.read_uint32(pdata_ptr)
            if wanted_ptr < 0x10000:
                return 0
            wl = self._mem.read_int32(wanted_ptr + WANTED_OFFSET_LEVEL)
            return max(0, min(6, wl))
        except ProcessReadError:
            return 0

    def read_nearby_cops(
        self,
        player: VehicleState,
        max_dist_m: float = 35.0,
        max_dz_m: float = 4.5,
    ) -> List[NpcPed]:
        """Read nearby active cop peds from GTA SA CPed Pool (used only when wanted > 0)."""
        if not player.in_vehicle or not self.ensure_attached() or self._mem is None:
            return []
        try:
            pool_ptr = self._mem.read_uint32(ADDR_PED_POOL)
            if pool_ptr < 0x10000:
                return []
            p_objs, p_map, size, _first_free = _POOL_HDR_STRUCT.unpack(
                self._mem.read_bytes(pool_ptr, _POOL_HDR_STRUCT.size)
            )
            if p_objs < 0x10000 or p_map < 0x10000 or size <= 0 or size > 256:
                return []
            bmap = self._mem.read_bytes(p_map, size)
            player_ped_ptr = self._mem.read_uint32(ADDR_PLAYER_PED)
            max_dist_sq = max_dist_m * max_dist_m
            out: List[NpcPed] = []

            for i in range(size):
                if (bmap[i] & 0x80) != 0:
                    continue
                pptr = p_objs + i * PED_POOL_STRIDE
                if pptr == player_ped_ptr:
                    continue
                try:
                    mat_ptr = self._mem.read_uint32(pptr + VEH_OFFSET_MATRIX)
                    if mat_ptr < 0x10000:
                        continue
                    ped_type = self._mem.read_uint32(pptr + PED_OFFSET_TYPE)
                    if ped_type != PED_TYPE_COP:
                        continue
                    mat_buf = self._mem.read_bytes(mat_ptr, MATRIX_SIZE)
                except ProcessReadError:
                    continue
                _fx, _fy, _fz, px, py, pz = parse_matrix(mat_buf)
                if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
                    continue
                if abs(pz - player.z) > max_dz_m:
                    continue
                dx = px - player.x
                dy = py - player.y
                if dx * dx + dy * dy <= max_dist_sq:
                    out.append(NpcPed(x=px, y=py, z=pz, ped_type=ped_type))
            return out
        except ProcessReadError:
            return []

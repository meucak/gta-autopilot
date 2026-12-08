"""Cross-platform low-overhead keyboard injection (XTest on Linux, SendInput on Windows)."""

from __future__ import annotations

import ctypes
import sys
from typing import Callable, Dict, List, Optional, Protocol, Set, Tuple

from gta_autopilot.pwm import KeyState

DRIVE_KEYS = ("w", "a", "s", "d", "space", "q", "e", "Up", "Down", "2")
HOTKEYS = ("F5", "F6", "F7", "F9", "Escape")

# Windows DirectInput8 hardware scan codes: (make_code, is_extended)
WIN_DRIVE_SCANCODES: Dict[str, Tuple[int, bool]] = {
    "w": (0x11, False),
    "a": (0x1E, False),
    "s": (0x1F, False),
    "d": (0x20, False),
    "space": (0x39, False),
    "q": (0x10, False),
    "e": (0x12, False),
    "2": (0x03, False),
    "Up": (0x48, True),
    "Down": (0x50, True),
}

WIN_HOTKEY_VK: Dict[str, int] = {
    "F5": 0x74,
    "F6": 0x75,
    "F7": 0x76,
    "F9": 0x78,
    "Escape": 0x1B,
}

_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_int32),
        ("dy", ctypes.c_int32),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_uint16),
        ("wParamH", ctypes.c_uint16),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("union", _INPUT_UNION),
    ]


class KeyboardDriver(Protocol):
    """Abstract keyboard output interface for live XTest or dry-run testing."""

    def apply(self, keys: KeyState) -> None: ...
    def release_all(self) -> None: ...
    def is_gta_focused(self) -> bool: ...
    def poll_hotkeys(self) -> Set[str]: ...
    def close(self) -> None: ...


class DummyKeyboard:
    """In-memory keyboard driver that records transitions without injecting OS events."""

    def __init__(self, focused: bool = True) -> None:
        self._focused = focused
        self.pressed: Dict[str, bool] = {k: False for k in DRIVE_KEYS}
        self.events: List[Tuple[str, str]] = []

    def _set_key(self, name: str, want: bool) -> None:
        if self.pressed[name] == want:
            return
        self.pressed[name] = want
        self.events.append(("press" if want else "release", name))

    def apply(self, keys: KeyState) -> None:
        # Enforce safety invariant: never press opposing keys simultaneously
        if keys.key_a and keys.key_d:
            raise ValueError("Refusing simultaneous A and D")
        if keys.key_w and keys.key_s:
            raise ValueError("Refusing simultaneous W and S")
        if keys.key_q and keys.key_e:
            raise ValueError("Refusing simultaneous Q and E")
        if keys.key_up and keys.key_down:
            raise ValueError("Refusing simultaneous Up and Down")

        # Release before pressing opposing key
        if not keys.key_a:
            self._set_key("a", False)
        if not keys.key_d:
            self._set_key("d", False)
        if not keys.key_w:
            self._set_key("w", False)
        if not keys.key_s:
            self._set_key("s", False)
        if not keys.key_space:
            self._set_key("space", False)
        if not keys.key_q:
            self._set_key("q", False)
        if not keys.key_e:
            self._set_key("e", False)
        if not keys.key_up:
            self._set_key("Up", False)
        if not keys.key_down:
            self._set_key("Down", False)
        if not keys.key_gear:
            self._set_key("2", False)

        if keys.key_a:
            self._set_key("a", True)
        if keys.key_d:
            self._set_key("d", True)
        if keys.key_w:
            self._set_key("w", True)
        if keys.key_s:
            self._set_key("s", True)
        if keys.key_space:
            self._set_key("space", True)
        if keys.key_q:
            self._set_key("q", True)
        if keys.key_e:
            self._set_key("e", True)
        if keys.key_up:
            self._set_key("Up", True)
        if keys.key_down:
            self._set_key("Down", True)
        if keys.key_gear:
            self._set_key("2", True)

    def release_all(self) -> None:
        for k in DRIVE_KEYS:
            self._set_key(k, False)

    def is_gta_focused(self) -> bool:
        return self._focused

    def poll_hotkeys(self) -> Set[str]:
        return set()

    def close(self) -> None:
        self.release_all()

    def __enter__(self) -> DummyKeyboard:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class XTestKeyboard:
    """Persistent X11 XTest keyboard driver with transition-only fake_input."""

    def __init__(self, display_name: Optional[str] = None) -> None:
        from Xlib import X, XK, display as xdisplay
        from Xlib.ext import xtest

        self._X = X
        self._xtest = xtest
        self._display = xdisplay.Display(display_name)
        if not self._display.has_extension("XTEST"):
            raise RuntimeError("X11 server does not support XTEST extension")

        self.drive_keycodes: Dict[str, int] = {}
        for k in DRIVE_KEYS:
            sym = XK.string_to_keysym(k)
            code = self._display.keysym_to_keycode(sym)
            if not code:
                raise RuntimeError(f"Failed to resolve X11 keycode for {k!r}")
            self.drive_keycodes[k] = code

        self.hotkey_keycodes: Dict[str, int] = {}
        for hk in HOTKEYS:
            sym = XK.string_to_keysym(hk)
            code = self._display.keysym_to_keycode(sym)
            if code:
                self.hotkey_keycodes[hk] = code

        self._pressed: Dict[str, bool] = {k: False for k in DRIVE_KEYS}
        self._prev_hotkeys: Dict[str, bool] = {hk: False for hk in self.hotkey_keycodes}
        self._atom_active = self._display.intern_atom("_NET_ACTIVE_WINDOW")
        self._atom_net_wm_name = self._display.intern_atom("_NET_WM_NAME")
        self._atom_utf8 = self._display.intern_atom("UTF8_STRING")

    def _emit(self, name: str, want: bool) -> bool:
        if self._pressed[name] == want:
            return False
        ev_type = self._X.KeyPress if want else self._X.KeyRelease
        self._xtest.fake_input(self._display, ev_type, self.drive_keycodes[name])
        self._pressed[name] = want
        return True

    def apply(self, keys: KeyState) -> None:
        if keys.key_a and keys.key_d:
            raise ValueError("Refusing simultaneous A and D")
        if keys.key_w and keys.key_s:
            raise ValueError("Refusing simultaneous W and S")
        if keys.key_q and keys.key_e:
            raise ValueError("Refusing simultaneous Q and E")
        if keys.key_up and keys.key_down:
            raise ValueError("Refusing simultaneous Up and Down")

        changed = False
        # Releases first so opposing keys can never overlap even for 1 X11 event
        if not keys.key_a:
            changed |= self._emit("a", False)
        if not keys.key_d:
            changed |= self._emit("d", False)
        if not keys.key_w:
            changed |= self._emit("w", False)
        if not keys.key_s:
            changed |= self._emit("s", False)
        if not keys.key_space:
            changed |= self._emit("space", False)
        if not keys.key_q:
            changed |= self._emit("q", False)
        if not keys.key_e:
            changed |= self._emit("e", False)
        if not keys.key_up:
            changed |= self._emit("Up", False)
        if not keys.key_down:
            changed |= self._emit("Down", False)
        if not keys.key_gear:
            changed |= self._emit("2", False)

        if keys.key_a:
            changed |= self._emit("a", True)
        if keys.key_d:
            changed |= self._emit("d", True)
        if keys.key_w:
            changed |= self._emit("w", True)
        if keys.key_s:
            changed |= self._emit("s", True)
        if keys.key_space:
            changed |= self._emit("space", True)
        if keys.key_q:
            changed |= self._emit("q", True)
        if keys.key_e:
            changed |= self._emit("e", True)
        if keys.key_up:
            changed |= self._emit("Up", True)
        if keys.key_down:
            changed |= self._emit("Down", True)
        if keys.key_gear:
            changed |= self._emit("2", True)

        if changed:
            self._display.flush()

    def release_all(self) -> None:
        changed = False
        for k in DRIVE_KEYS:
            changed |= self._emit(k, False)
        if changed:
            self._display.flush()

    def is_gta_focused(self) -> bool:
        try:
            root = self._display.screen().root
            prop = root.get_full_property(self._atom_active, self._X.AnyPropertyType)
            if not prop or not prop.value:
                return False
            win_id = int(prop.value[0])
            if win_id == 0:
                return False
            win = self._display.create_resource_object("window", win_id)

            names: List[str] = []
            net_name = win.get_full_property(self._atom_net_wm_name, self._atom_utf8)
            if net_name and net_name.value:
                val = net_name.value
                names.append(val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else str(val))
            wm_name = win.get_wm_name()
            if wm_name:
                names.append(str(wm_name))
            wm_cls = win.get_wm_class()
            if wm_cls:
                names.extend(str(c) for c in wm_cls if c)

            combined = " ".join(names).lower()
            return ("gta" in combined) or ("san andreas" in combined)
        except Exception:
            return False

    def poll_hotkeys(self) -> Set[str]:
        triggered: Set[str] = set()
        try:
            keymap = self._display.query_keymap()
        except Exception:
            return triggered
        for hk, code in self.hotkey_keycodes.items():
            byte_idx = code // 8
            bit_mask = 1 << (code % 8)
            down = bool(keymap[byte_idx] & bit_mask)
            if down and not self._prev_hotkeys[hk]:
                triggered.add(hk)
            self._prev_hotkeys[hk] = down
        return triggered

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            try:
                self._display.close()
            except Exception:
                pass

    def __enter__(self) -> XTestKeyboard:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class Win32Keyboard:
    """Windows DirectInput8 hardware-scancode SendInput driver with GetAsyncKeyState hotkeys."""

    INPUT_KEYBOARD = 1
    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_SCANCODE = 0x0008

    def __init__(
        self,
        user32: Optional[object] = None,
        pid_provider: Optional[Callable[[], Optional[int]]] = None,
    ) -> None:
        if user32 is None:
            u32 = ctypes.WinDLL("user32", use_last_error=True)
            u32.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(_INPUT), ctypes.c_int]
            u32.SendInput.restype = ctypes.c_uint
            u32.GetAsyncKeyState.argtypes = [ctypes.c_int]
            u32.GetAsyncKeyState.restype = ctypes.c_int16
            u32.GetForegroundWindow.argtypes = []
            u32.GetForegroundWindow.restype = ctypes.c_void_p
            u32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
            u32.GetWindowTextW.restype = ctypes.c_int
            u32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            u32.GetWindowThreadProcessId.restype = ctypes.c_uint32
            self._u32 = u32
        else:
            self._u32 = user32

        if pid_provider is None:
            from gta_autopilot.memory import find_gta_sa_pid

            self._pid_provider: Callable[[], Optional[int]] = find_gta_sa_pid
        else:
            self._pid_provider = pid_provider

        self._pressed: Dict[str, bool] = {k: False for k in DRIVE_KEYS}
        self._prev_hotkeys: Dict[str, bool] = {hk: False for hk in WIN_HOTKEY_VK}

    def _emit(self, name: str, want: bool) -> bool:
        if self._pressed[name] == want:
            return False
        scan, extended = WIN_DRIVE_SCANCODES[name]
        flags = self.KEYEVENTF_SCANCODE
        if extended:
            flags |= self.KEYEVENTF_EXTENDEDKEY
        if not want:
            flags |= self.KEYEVENTF_KEYUP
        inp = _INPUT(
            type=self.INPUT_KEYBOARD,
            union=_INPUT_UNION(
                ki=_KEYBDINPUT(wVk=0, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
            ),
        )
        self._u32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        self._pressed[name] = want
        return True

    def apply(self, keys: KeyState) -> None:
        if keys.key_a and keys.key_d:
            raise ValueError("Refusing simultaneous A and D")
        if keys.key_w and keys.key_s:
            raise ValueError("Refusing simultaneous W and S")
        if keys.key_q and keys.key_e:
            raise ValueError("Refusing simultaneous Q and E")
        if keys.key_up and keys.key_down:
            raise ValueError("Refusing simultaneous Up and Down")

        if not keys.key_a:
            self._emit("a", False)
        if not keys.key_d:
            self._emit("d", False)
        if not keys.key_w:
            self._emit("w", False)
        if not keys.key_s:
            self._emit("s", False)
        if not keys.key_space:
            self._emit("space", False)
        if not keys.key_q:
            self._emit("q", False)
        if not keys.key_e:
            self._emit("e", False)
        if not keys.key_up:
            self._emit("Up", False)
        if not keys.key_down:
            self._emit("Down", False)
        if not keys.key_gear:
            self._emit("2", False)

        if keys.key_a:
            self._emit("a", True)
        if keys.key_d:
            self._emit("d", True)
        if keys.key_w:
            self._emit("w", True)
        if keys.key_s:
            self._emit("s", True)
        if keys.key_space:
            self._emit("space", True)
        if keys.key_q:
            self._emit("q", True)
        if keys.key_e:
            self._emit("e", True)
        if keys.key_up:
            self._emit("Up", True)
        if keys.key_down:
            self._emit("Down", True)
        if keys.key_gear:
            self._emit("2", True)

    def release_all(self) -> None:
        for k in DRIVE_KEYS:
            self._emit(k, False)

    def is_gta_focused(self) -> bool:
        try:
            hwnd = self._u32.GetForegroundWindow()
            if not hwnd:
                return False
            buf = ctypes.create_unicode_buffer(256)
            self._u32.GetWindowTextW(hwnd, buf, 256)
            title = buf.value.lower()
            if "gta" in title or "san andreas" in title:
                return True
            gta_pid = self._pid_provider()
            if gta_pid is not None:
                win_pid = ctypes.c_uint32(0)
                self._u32.GetWindowThreadProcessId(hwnd, ctypes.byref(win_pid))
                return int(win_pid.value) == int(gta_pid)
            return False
        except Exception:
            return False

    def poll_hotkeys(self) -> Set[str]:
        triggered: Set[str] = set()
        try:
            for hk, vk in WIN_HOTKEY_VK.items():
                down = bool(self._u32.GetAsyncKeyState(vk) & 0x8000)
                if down and not self._prev_hotkeys[hk]:
                    triggered.add(hk)
                self._prev_hotkeys[hk] = down
        except Exception:
            pass
        return triggered

    def close(self) -> None:
        self.release_all()

    def __enter__(self) -> Win32Keyboard:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def create_live_keyboard(display_name: Optional[str] = None) -> KeyboardDriver:
    """Create platform-native live keyboard driver (Win32 SendInput or X11 XTest)."""
    if sys.platform == "win32":
        return Win32Keyboard()
    return XTestKeyboard(display_name)

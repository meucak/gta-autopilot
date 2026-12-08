"""X11 XTest low-overhead keyboard injection, focus guard, and hotkey polling."""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol, Set, Tuple

from Xlib import X, XK, display as xdisplay
from Xlib.ext import xtest

from gta_autopilot.pwm import KeyState

DRIVE_KEYS = ("w", "a", "s", "d", "space", "q", "e", "Up", "Down", "2")
HOTKEYS = ("F5", "F6", "F7", "F9", "Escape")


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
        ev_type = X.KeyPress if want else X.KeyRelease
        xtest.fake_input(self._display, ev_type, self.drive_keycodes[name])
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
            prop = root.get_full_property(self._atom_active, X.AnyPropertyType)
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

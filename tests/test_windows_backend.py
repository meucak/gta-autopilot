"""Cross-platform tests for Windows Win32Keyboard, WindowsProcessMemory, and path resolution."""

from __future__ import annotations

import ctypes
from pathlib import Path
from types import SimpleNamespace

import pytest

from gta_autopilot.config import resolve_paths_dir
from gta_autopilot.keyboard import (
    _INPUT,
    DRIVE_KEYS,
    WIN_DRIVE_SCANCODES,
    WIN_HOTKEY_VK,
    Win32Keyboard,
)
from gta_autopilot.memory import ProcessReadError, WindowsProcessMemory
from gta_autopilot.pwm import KeyState


def test_win32_input_struct_size_and_scancode_coverage() -> None:
    expected_size = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
    assert ctypes.sizeof(_INPUT) == expected_size
    assert set(WIN_DRIVE_SCANCODES.keys()) == set(DRIVE_KEYS)
    assert WIN_DRIVE_SCANCODES["Up"][1] is True
    assert WIN_DRIVE_SCANCODES["Down"][1] is True
    assert WIN_DRIVE_SCANCODES["w"][1] is False


def test_win32_keyboard_apply_release_before_press_and_hotkeys() -> None:
    sent: list[tuple[int, int, int]] = []

    class FakeUser32:
        def __init__(self) -> None:
            self.vk_state = {vk: 0 for vk in WIN_HOTKEY_VK.values()}
            self.fg = 100
            self.title = "GTA: San Andreas"

        def SendInput(self, count: int, ptr: object, size: int) -> int:
            assert count == 1
            assert size == ctypes.sizeof(_INPUT)
            inp = ctypes.cast(ptr, ctypes.POINTER(_INPUT)).contents
            sent.append((inp.type, inp.union.ki.wScan, inp.union.ki.dwFlags))
            return 1

        def GetAsyncKeyState(self, vk: int) -> int:
            return self.vk_state.get(vk, 0)

        def GetForegroundWindow(self) -> int:
            return self.fg

        def GetWindowTextW(self, hwnd: int, buf: object, _maxc: int) -> int:
            buf.value = self.title
            return len(self.title)

        def GetWindowThreadProcessId(self, _hwnd: int, pid_ptr: object) -> int:
            return 1

    u32 = FakeUser32()
    kb = Win32Keyboard(user32=u32, pid_provider=lambda: 999)

    assert kb.is_gta_focused() is True
    u32.title = "Notepad"
    assert kb.is_gta_focused() is False

    # Opposing keys must raise ValueError
    with pytest.raises(ValueError):
        kb.apply(KeyState(key_a=True, key_d=True))
    with pytest.raises(ValueError):
        kb.apply(KeyState(key_up=True, key_down=True))

    # Press W + Up (Up is extended scancode 0x48)
    kb.apply(KeyState(key_w=True, key_up=True))
    assert (1, 0x11, Win32Keyboard.KEYEVENTF_SCANCODE) in sent
    assert (1, 0x48, Win32Keyboard.KEYEVENTF_SCANCODE | Win32Keyboard.KEYEVENTF_EXTENDEDKEY) in sent
    sent.clear()

    # Transition Up -> Down must release Up BEFORE pressing Down
    kb.apply(KeyState(key_w=True, key_down=True))
    assert len(sent) == 2
    assert sent[0] == (
        1,
        0x48,
        Win32Keyboard.KEYEVENTF_SCANCODE | Win32Keyboard.KEYEVENTF_EXTENDEDKEY | Win32Keyboard.KEYEVENTF_KEYUP,
    )
    assert sent[1] == (
        1,
        0x50,
        Win32Keyboard.KEYEVENTF_SCANCODE | Win32Keyboard.KEYEVENTF_EXTENDEDKEY,
    )

    # Rising-edge hotkey detection (F5 held across 2 polls triggers once)
    u32.vk_state[WIN_HOTKEY_VK["F5"]] = -32768  # 0x8000 signed int16
    assert kb.poll_hotkeys() == {"F5"}
    assert kb.poll_hotkeys() == set()
    u32.vk_state[WIN_HOTKEY_VK["F5"]] = 0
    assert kb.poll_hotkeys() == set()

    kb.close()
    assert not any(kb._pressed.values())


def test_windows_process_memory_read_and_error() -> None:
    payload = b"\x01\x02\x03\x04ABCD"

    class FakeKernel32:
        def __init__(self, fail_read: bool = False) -> None:
            self.fail_read = fail_read
            self.closed = False

        def OpenProcess(self, access: int, inherit: int, pid: int) -> int:
            return 42 if pid == 1234 else 0

        def ReadProcessMemory(self, handle, addr, buf, size, nread_ptr) -> int:
            if self.fail_read:
                return 0
            ctypes.memmove(buf, payload[:size], size)
            out_len = ctypes.cast(nread_ptr, ctypes.POINTER(ctypes.c_size_t))
            out_len[0] = size
            return 1

        def CloseHandle(self, _handle) -> int:
            self.closed = True
            return 1

    fk = FakeKernel32()
    mem = WindowsProcessMemory(1234, kernel32=fk)
    assert mem.read_bytes(0xB6F5F0, 8) == payload
    assert mem.read_uint32(0xB6F5F0) == 0x04030201
    mem.close()
    assert fk.closed is True

    fk_fail = FakeKernel32(fail_read=True)
    mem_fail = WindowsProcessMemory(1234, kernel32=fk_fail)
    with pytest.raises(ProcessReadError):
        mem_fail.read_bytes(0xB6F5F0, 4)

    with pytest.raises(ProcessReadError):
        WindowsProcessMemory(9999, kernel32=fk)


def test_resolve_paths_dir_prefers_valid_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    valid_dir = tmp_path / "GTA San Andreas" / "data" / "Paths"
    valid_dir.mkdir(parents=True)
    (valid_dir / "NODES0.DAT").write_bytes(b"0" * 16)

    assert resolve_paths_dir(str(valid_dir)) == valid_dir

    # Fallback to cwd/data/Paths when configured path does not exist
    monkeypatch.chdir(tmp_path / "GTA San Andreas")
    assert resolve_paths_dir("/nonexistent/paths") == Path.cwd() / "data" / "Paths"

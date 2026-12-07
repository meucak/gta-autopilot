"""Tests for DummyKeyboard and XTestKeyboard drivers."""

from __future__ import annotations

import pytest

from gta_autopilot.keyboard import DummyKeyboard, XTestKeyboard
from gta_autopilot.pwm import KeyState


def test_dummy_keyboard_tracks_transitions_and_releases_opposites_first() -> None:
    kb = DummyKeyboard()
    kb.apply(KeyState(key_a=True, key_w=True))
    assert kb.pressed == {"a": True, "d": False, "w": True, "s": False, "space": False}
    assert ("press", "a") in kb.events
    assert ("press", "w") in kb.events

    # Switch from A -> D and pulse handbrake: must release A before pressing D
    kb.events.clear()
    kb.apply(KeyState(key_d=True, key_w=True, key_space=True))
    assert kb.events == [("release", "a"), ("press", "d"), ("press", "space")]
    assert kb.pressed == {"a": False, "d": True, "w": True, "s": False, "space": True}

    kb.release_all()
    assert kb.pressed == {"a": False, "d": False, "w": False, "s": False, "space": False}


def test_xtest_keyboard_initializes_and_releases_safely() -> None:
    try:
        kb = XTestKeyboard()
    except Exception as exc:
        pytest.skip(f"X11 display unavailable in test environment: {exc}")
        return

    try:
        assert set(kb.drive_keycodes.keys()) == {"w", "a", "s", "d", "space"}
        assert all(code > 0 for code in kb.drive_keycodes.values())
        assert set(kb.hotkey_keycodes.keys()) == {"F5", "F6", "F7"}
        # Calling release_all when nothing is pressed must be a clean no-op
        kb.release_all()
        assert isinstance(kb.is_gta_focused(), bool)
        assert isinstance(kb.poll_hotkeys(), set)
    finally:
        kb.close()

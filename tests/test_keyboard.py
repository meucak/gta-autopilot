"""Tests for DummyKeyboard and XTestKeyboard drivers."""

from __future__ import annotations

import pytest

from gta_autopilot.keyboard import DummyKeyboard, XTestKeyboard
from gta_autopilot.pwm import KeyState


def test_dummy_keyboard_tracks_transitions_and_releases_opposites_first() -> None:
    kb = DummyKeyboard()
    kb.apply(KeyState(key_a=True, key_w=True))
    assert kb.pressed == {
        "a": True,
        "d": False,
        "w": True,
        "s": False,
        "space": False,
        "q": False,
        "e": False,
        "Up": False,
        "Down": False,
        "2": False,
    }
    assert ("press", "a") in kb.events
    assert ("press", "w") in kb.events

    # Switch from A -> D and pulse handbrake: must release A before pressing D
    kb.events.clear()
    kb.apply(KeyState(key_d=True, key_w=True, key_space=True))
    assert kb.events == [("release", "a"), ("press", "d"), ("press", "space")]
    assert kb.pressed["d"] is True and kb.pressed["a"] is False and kb.pressed["space"] is True

    # Flight keys Q/E and Up/Down release opposites first
    kb.events.clear()
    kb.apply(KeyState(key_q=True, key_up=True))
    assert ("press", "q") in kb.events
    assert ("press", "Up") in kb.events
    kb.events.clear()
    kb.apply(KeyState(key_e=True, key_down=True))
    assert kb.events.index(("release", "q")) < kb.events.index(("press", "e"))
    assert kb.events.index(("release", "Up")) < kb.events.index(("press", "Down"))

    with pytest.raises(ValueError):
        kb.apply(KeyState(key_q=True, key_e=True))
    with pytest.raises(ValueError):
        kb.apply(KeyState(key_up=True, key_down=True))

    kb.events.clear()
    kb.apply(KeyState(key_gear=True))
    assert kb.pressed["2"] is True
    assert kb.events == [("release", "e"), ("release", "Down"), ("press", "2")]

    kb.release_all()
    assert all(not v for v in kb.pressed.values())


def test_xtest_keyboard_initializes_and_releases_safely() -> None:
    try:
        kb = XTestKeyboard()
    except Exception as exc:
        pytest.skip(f"X11 display unavailable in test environment: {exc}")
        return

    try:
        assert set(kb.drive_keycodes.keys()) == {"w", "a", "s", "d", "space", "q", "e", "Up", "Down", "2"}
        assert all(code > 0 for code in kb.drive_keycodes.values())
        assert set(kb.hotkey_keycodes.keys()) == {"F5", "F6", "F7", "F9", "Escape"}
        # Calling release_all when nothing is pressed must be a clean no-op
        kb.release_all()
        assert isinstance(kb.is_gta_focused(), bool)
        assert isinstance(kb.poll_hotkeys(), set)
    finally:
        kb.close()

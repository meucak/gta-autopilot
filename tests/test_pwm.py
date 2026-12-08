"""Tests for PWM bas-cek keyboard modulator."""

from __future__ import annotations

import pytest

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.pwm import FlightPulseModulator, KeyboardPulseModulator, PwmAxis


def test_pwm_axis_deadzone_full_hold_and_mutual_exclusion() -> None:
    axis = PwmAxis(period_ms=100.0, min_pulse_ms=25.0, deadzone=0.1, full_hold=0.8)

    # Deadzone: nothing pressed
    assert axis.evaluate(0.05, now_s=0.01) == (False, False)
    assert axis.evaluate(-0.09, now_s=0.02) == (False, False)

    # Full hold: continuous True on one side only
    for ms in range(0, 200, 10):
        pos, neg = axis.evaluate(0.9, now_s=ms / 1000.0)
        assert (pos, neg) == (True, False)
        pos2, neg2 = axis.evaluate(-0.85, now_s=ms / 1000.0)
        assert (pos2, neg2) == (False, True)


def test_pwm_axis_duty_cycle_fraction() -> None:
    axis = PwmAxis(period_ms=100.0, min_pulse_ms=20.0, deadzone=0.1, full_hold=0.9)
    # Midpoint u=0.5 -> (0.5 - 0.1) / (0.9 - 0.1) = 0.5 -> duty = 0.20 + 0.5 * 0.80 = 0.60
    # Over 100 ticks of 1ms, positive should be True ~60 times, never both True.
    on_count = 0
    for ms in range(100):
        pos, neg = axis.evaluate(0.5, now_s=ms / 1000.0)
        assert not (pos and neg)
        assert neg is False
        if pos:
            on_count += 1
    assert 58 <= on_count <= 62


def test_keyboard_pulse_modulator_never_presses_opposing_keys() -> None:
    cfg = AutopilotConfig()
    mod = KeyboardPulseModulator(cfg)
    for tick in range(120):
        t = tick / 60.0
        u_s = 0.45 if tick < 60 else -0.45
        u_t = 0.50 if tick < 60 else -0.50
        keys = mod.step(u_steer=u_s, u_throttle=u_t, now_s=t)
        assert not (keys.key_a and keys.key_d)
        assert not (keys.key_w and keys.key_s)


def test_flight_pulse_modulator_axes_and_mutual_exclusion() -> None:
    cfg = AutopilotConfig()
    fmod = FlightPulseModulator(cfg)
    for tick in range(120):
        t = tick / 60.0
        sign = 1.0 if tick < 60 else -1.0
        keys = fmod.step(
            u_throttle=0.8 * sign,
            u_pitch=0.7 * sign,
            u_roll=0.7 * sign,
            u_yaw=0.7 * sign,
            now_s=t,
        )
        assert not (keys.key_w and keys.key_s)
        assert not (keys.key_up and keys.key_down)
        assert not (keys.key_a and keys.key_d)
        assert not (keys.key_q and keys.key_e)

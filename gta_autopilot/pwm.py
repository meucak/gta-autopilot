"""PWM keyboard pulse-width ("bas-cek") modulator for W/A/S/D keys."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from gta_autopilot.config import AutopilotConfig


@dataclass(frozen=True, slots=True)
class KeyState:
    """Instantaneous boolean state for driving keys."""

    key_a: bool = False
    key_d: bool = False
    key_w: bool = False
    key_s: bool = False
    key_space: bool = False
    key_q: bool = False
    key_e: bool = False
    key_up: bool = False
    key_down: bool = False
    key_gear: bool = False


class PwmAxis:
    """Converts a signed control command in [-1, +1] into discrete pulse states."""

    def __init__(
        self,
        period_ms: float,
        min_pulse_ms: float,
        deadzone: float,
        full_hold: float,
    ) -> None:
        self.period_s = period_ms / 1000.0
        self.min_duty = min_pulse_ms / period_ms
        self.deadzone = deadzone
        self.full_hold = full_hold
        self._active_sign = 0
        self._phase_origin_s = 0.0

    def reset(self) -> None:
        self._active_sign = 0
        self._phase_origin_s = 0.0

    def evaluate(self, u: float, now_s: float) -> Tuple[bool, bool]:
        """Return (pos_pressed, neg_pressed); never both True."""
        mag = abs(u)
        enter_thresh = self.deadzone
        exit_thresh = self.deadzone * 0.65
        if (self._active_sign == 0 and mag < enter_thresh) or (self._active_sign != 0 and mag < exit_thresh):
            self._active_sign = 0
            return (False, False)

        sign = 1 if u > 0.0 else -1
        if sign != self._active_sign:
            self._active_sign = sign
            self._phase_origin_s = now_s

        if mag >= self.full_hold:
            duty = 1.0
        else:
            frac = (mag - self.deadzone) / (self.full_hold - self.deadzone)
            duty = self.min_duty + frac * (1.0 - self.min_duty)

        if duty >= 1.0:
            active = True
        else:
            elapsed = max(0.0, now_s - self._phase_origin_s)
            phase = (elapsed % self.period_s) / self.period_s
            active = phase < duty

        if not active:
            return (False, False)
        return (True, False) if sign > 0 else (False, True)


class KeyboardPulseModulator:
    """Dual-axis PWM modulator for steering (A/D) and throttle/brake (W/S)."""

    def __init__(self, cfg: AutopilotConfig) -> None:
        self.steer_axis = PwmAxis(
            period_ms=cfg.pwm_steer_period_ms,
            min_pulse_ms=cfg.pwm_steer_min_pulse_ms,
            deadzone=cfg.pwm_steer_deadzone,
            full_hold=cfg.pwm_steer_full_hold,
        )
        self.throttle_axis = PwmAxis(
            period_ms=cfg.pwm_throttle_period_ms,
            min_pulse_ms=cfg.pwm_throttle_min_pulse_ms,
            deadzone=0.08,
            full_hold=0.80,
        )

    def reset(self) -> None:
        self.steer_axis.reset()
        self.throttle_axis.reset()

    def step(
        self,
        u_steer: float,
        u_throttle: float,
        now_s: float,
        handbrake: bool = False,
        lean_forward: bool = False,
    ) -> KeyState:
        key_a, key_d = self.steer_axis.evaluate(u_steer, now_s)
        key_w, key_s = self.throttle_axis.evaluate(u_throttle, now_s)
        return KeyState(
            key_a=key_a,
            key_d=key_d,
            key_w=key_w,
            key_s=key_s,
            key_space=handbrake,
            key_up=lean_forward,
        )


class FlightPulseModulator:
    """4-axis PWM modulator for helicopter and airplane flight controls."""

    def __init__(self, cfg: AutopilotConfig) -> None:
        p_ms = cfg.flight_pwm_period_ms
        m_ms = cfg.flight_pwm_min_pulse_ms
        self.throttle_axis = PwmAxis(
            period_ms=p_ms,
            min_pulse_ms=m_ms,
            deadzone=0.06,
            full_hold=0.75,
        )
        self.pitch_axis = PwmAxis(
            period_ms=p_ms,
            min_pulse_ms=m_ms,
            deadzone=0.08,
            full_hold=0.65,
        )
        self.roll_axis = PwmAxis(
            period_ms=p_ms,
            min_pulse_ms=m_ms,
            deadzone=0.08,
            full_hold=0.65,
        )
        self.yaw_axis = PwmAxis(
            period_ms=p_ms,
            min_pulse_ms=m_ms,
            deadzone=0.08,
            full_hold=0.65,
        )

    def reset(self) -> None:
        self.throttle_axis.reset()
        self.pitch_axis.reset()
        self.roll_axis.reset()
        self.yaw_axis.reset()

    def step(
        self,
        u_throttle: float,
        u_pitch: float,
        u_roll: float,
        u_yaw: float,
        now_s: float,
        gear_toggle: bool = False,
    ) -> KeyState:
        key_w, key_s = self.throttle_axis.evaluate(u_throttle, now_s)
        # +u_pitch = nose UP -> Down arrow; -u_pitch = nose DOWN -> Up arrow
        key_down, key_up = self.pitch_axis.evaluate(u_pitch, now_s)
        # +u_roll = bank RIGHT -> D; -u_roll = bank LEFT -> A
        key_d, key_a = self.roll_axis.evaluate(u_roll, now_s)
        # +u_yaw = yaw LEFT -> Q; -u_yaw = yaw RIGHT -> E
        key_q, key_e = self.yaw_axis.evaluate(u_yaw, now_s)
        return KeyState(
            key_a=key_a,
            key_d=key_d,
            key_w=key_w,
            key_s=key_s,
            key_q=key_q,
            key_e=key_e,
            key_up=key_up,
            key_down=key_down,
            key_gear=gear_toggle,
        )

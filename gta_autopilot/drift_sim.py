"""Dynamic rear-slip RWD car physics simulator for F9 Drift Mode validation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.controller import RouteTracker, clamp
from gta_autopilot.drift import PHASE_SUSTAIN, DriftController
from gta_autopilot.memory import VehicleState
from gta_autopilot.pwm import KeyboardPulseModulator
from gta_autopilot.road_graph import Point3D


@dataclass(frozen=True, slots=True)
class DriftSimResult:
    """Closed-loop drift benchmark summary."""

    arrived: bool
    sim_time_s: float
    steps: int
    drift_events: int
    sustained_drift_s: float
    max_slip_deg: float
    countersteer_ticks: int
    spinouts: int
    rms_cte_m: float
    max_cte_m: float
    avg_speed_kmh: float
    remaining_m: float


class DriftCarModel:
    """Planar 3-DOF RWD drift car modeled after GTA SA ELEGY handling.cfg."""

    MASS_KG = 1500.0
    IZ = 3200.0
    LF_M = 1.25
    LR_M = 1.35
    MAX_STEER_RAD = 0.61  # 35 deg (Elegy SteeringLock)
    STEER_RAMP_RAD_S = 4.4
    STEER_RETURN_RAD_S = 5.4

    def __init__(self, x: float, y: float, z: float, heading: float, speed_mps: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.z = z
        self.heading = heading
        self.vx = speed_mps
        self.vy = 0.0
        self.yaw_rate = 0.0
        self.steer = 0.0

    def step(
        self,
        key_a: bool,
        key_d: bool,
        key_w: bool,
        key_s: bool,
        key_space: bool,
        dt: float,
    ) -> None:
        if key_a and not key_d:
            self.steer = min(self.MAX_STEER_RAD, self.steer + self.STEER_RAMP_RAD_S * dt)
        elif key_d and not key_a:
            self.steer = max(-self.MAX_STEER_RAD, self.steer - self.STEER_RAMP_RAD_S * dt)
        else:
            if self.steer > 0.0:
                self.steer = max(0.0, self.steer - self.STEER_RETURN_RAD_S * dt)
            elif self.steer < 0.0:
                self.steer = min(0.0, self.steer + self.STEER_RETURN_RAD_S * dt)

        speed_mag = math.hypot(self.vx, self.vy)
        eff_steer = self.steer / (1.0 + 0.014 * speed_mag)

        vx_safe = max(abs(self.vx), 2.0) * (1.0 if self.vx >= 0.0 else -1.0)
        alpha_f = eff_steer - math.atan2(self.vy + self.LF_M * self.yaw_rate, abs(vx_safe))
        alpha_r = -math.atan2(self.vy - self.LR_M * self.yaw_rate, abs(vx_safe))

        g = 9.81
        fz_f = self.MASS_KG * g * (self.LR_M / (self.LF_M + self.LR_M))
        fz_r = self.MASS_KG * g * (self.LF_M / (self.LF_M + self.LR_M))

        mu_f = 1.02
        mu_r = 0.90
        if key_space:
            mu_r *= 0.26
        elif key_w and abs(alpha_r) > 0.14:
            # RWD power-over reduces available lateral rear grip while sustaining slip
            mu_r *= 0.62

        fy_f = mu_f * fz_f * math.tanh(5.4 * alpha_f)
        fy_r = mu_r * fz_r * math.tanh(4.8 * alpha_r)

        fx_drive = 0.0
        if key_w and not key_s:
            fx_drive = 7.4 * self.MASS_KG
        elif key_s and not key_w:
            fx_drive = (-11.0 if self.vx > 0.4 else -4.0) * self.MASS_KG

        if key_space and self.vx > 0.5:
            fx_drive -= 4.2 * self.MASS_KG

        drag = 0.35 * self.vx * abs(self.vx) + 220.0 * (1.0 if self.vx > 0.1 else (-1.0 if self.vx < -0.1 else 0.0))

        ax_body = (fx_drive - fy_f * math.sin(eff_steer) - drag) / self.MASS_KG + self.vy * self.yaw_rate
        ay_body = (fy_f * math.cos(eff_steer) + fy_r) / self.MASS_KG - self.vx * self.yaw_rate
        yaw_acc = (self.LF_M * fy_f * math.cos(eff_steer) - self.LR_M * fy_r) / self.IZ - 0.55 * self.yaw_rate

        self.vx = clamp(self.vx + ax_body * dt, -8.0, 42.0)
        self.vy = clamp(self.vy + ay_body * dt, -28.0, 28.0)
        self.yaw_rate = clamp(self.yaw_rate + yaw_acc * dt, -4.5, 4.5)

        if not key_s and abs(self.vx) < 0.15 and abs(fx_drive) < 10.0:
            self.vx = 0.0
            self.vy *= 0.85

        self.heading = math.atan2(
            math.sin(self.heading + self.yaw_rate * dt),
            math.cos(self.heading + self.yaw_rate * dt),
        )
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        # Body (+vx forward, +vy left) -> world velocity
        vx_world = self.vx * ch - self.vy * sh
        vy_world = self.vx * sh + self.vy * ch
        self.x += vx_world * dt
        self.y += vy_world * dt

    def to_state(self) -> VehicleState:
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        vx_w = self.vx * ch - self.vy * sh
        vy_w = self.vx * sh + self.vy * ch
        spd = math.hypot(self.vx, self.vy)
        return VehicleState(
            in_vehicle=True,
            x=self.x,
            y=self.y,
            z=self.z,
            fx=ch,
            fy=sh,
            fz=0.0,
            heading=self.heading,
            speed_mps=spd,
            speed_kmh=spd * 3.6,
            forward_speed_mps=self.vx,
            yaw_rate=self.yaw_rate,
            steer_angle=self.steer,
            vx_mps=vx_w,
            vy_mps=vy_w,
            vz_mps=0.0,
        )


def run_drift_sim(
    polyline: List[Point3D],
    cfg: AutopilotConfig,
    max_sim_s: float = 95.0,
) -> DriftSimResult:
    """Run DriftController + fast drift PWM closed-loop against DriftCarModel."""
    if len(polyline) < 2:
        raise ValueError("Drift simulation polyline requires >= 2 points")

    p0, p1 = polyline[0], polyline[1]
    init_hdg = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    car = DriftCarModel(p0[0], p0[1], p0[2], init_hdg, speed_mps=12.0)

    tracker = RouteTracker(polyline)
    ctrl = DriftController(cfg)
    normal_pwm = KeyboardPulseModulator(cfg)
    drift_pwm = KeyboardPulseModulator(
        cfg.__class__(
            **{
                **cfg.to_dict(),
                "pwm_steer_period_ms": cfg.drift_pwm_steer_period_ms,
                "pwm_steer_min_pulse_ms": cfg.drift_pwm_steer_min_pulse_ms,
                "pwm_steer_deadzone": 0.07,
            }
        )
    )

    dt = 1.0 / cfg.loop_hz
    total_steps = int(max_sim_s * cfg.loop_hz)
    ctrl_period_ticks = max(1, cfg.loop_hz // 30)

    ctes: List[float] = []
    speeds: List[float] = []
    max_slip_deg = 0.0
    countersteer_ticks = 0
    spinouts = 0
    in_spinout = False
    arrived = False
    remaining_m = tracker.total_length_m

    last_track = tracker.update(car.to_state(), cfg)
    last_cmd, last_telem = ctrl.compute(car.to_state(), last_track, tracker, dt * ctrl_period_ticks)
    steps_run = 0

    for tick in range(total_steps):
        sim_t = tick * dt
        st = car.to_state()
        if tick % ctrl_period_ticks == 0:
            last_track = tracker.update(st, cfg)
            car.z = last_track.road_z
            remaining_m = last_track.remaining_m
            if last_track.arrived:
                arrived = True
                steps_run = tick + 1
                break
            last_cmd, last_telem = ctrl.compute(st, last_track, tracker, dt * ctrl_period_ticks)
            if last_telem.active_countersteer:
                countersteer_ticks += 1

        slip_abs = abs(math.degrees(st.slip_angle_rad))
        max_slip_deg = max(max_slip_deg, slip_abs)
        if slip_abs > 65.0:
            if not in_spinout:
                spinouts += 1
                in_spinout = True
        elif slip_abs < 45.0:
            in_spinout = False

        active_pwm = drift_pwm if last_telem.phase in ("INITIATE", PHASE_SUSTAIN) else normal_pwm
        keys = active_pwm.step(last_cmd.u_steer, last_cmd.u_throttle, sim_t, handbrake=last_cmd.handbrake)
        car.step(keys.key_a, keys.key_d, keys.key_w, keys.key_s, keys.key_space, dt)

        ctes.append(last_track.cte_m)
        speeds.append(st.speed_kmh)
        steps_run = tick + 1

    n = max(1, len(ctes))
    rms_cte = math.sqrt(sum(c * c for c in ctes) / n)
    max_cte = max((abs(c) for c in ctes), default=0.0)
    return DriftSimResult(
        arrived=arrived,
        sim_time_s=steps_run * dt,
        steps=steps_run,
        drift_events=ctrl.drift_events,
        sustained_drift_s=last_telem.total_drift_s,
        max_slip_deg=max_slip_deg,
        countersteer_ticks=countersteer_ticks,
        spinouts=spinouts,
        rms_cte_m=rms_cte,
        max_cte_m=max_cte,
        avg_speed_kmh=sum(speeds) / n if speeds else 0.0,
        remaining_m=remaining_m,
    )

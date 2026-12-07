"""Closed-loop 2D bicycle physics simulator with GTA SA keyboard steering dynamics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import List, Optional

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.controller import CenterlineController, ControlCommand, RouteTracker, clamp
from gta_autopilot.memory import VehicleState
from gta_autopilot.pwm import KeyboardPulseModulator
from gta_autopilot.road_graph import Point3D
from gta_autopilot.telemetry import TelemetryLogger


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Outcome and metrics from a closed-loop simulator run."""

    arrived: bool
    sim_time_s: float
    steps: int
    rms_cte_m: float
    max_cte_m: float
    p95_cte_m: float
    steer_flip_hz: float
    avg_speed_kmh: float
    avg_tick_ms: float
    remaining_m: float


class BicycleCarModel:
    """Kinematic/dynamic sedan model approximating GTA SA keyboard A/D/W/S handling."""

    WHEELBASE_M = 2.6
    MAX_STEER_RAD = 0.55
    STEER_RAMP_RAD_S = 3.2
    STEER_RETURN_RAD_S = 4.5

    def __init__(self, x: float, y: float, z: float, heading: float, speed_mps: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.z = z
        self.heading = heading
        self.v = speed_mps
        self.steer = 0.0
        self.yaw_rate = 0.0

    def step(self, key_a: bool, key_d: bool, key_w: bool, key_s: bool, dt: float) -> None:
        # Steering actuator with ramp + self-centering
        if key_a and not key_d:
            self.steer = min(self.MAX_STEER_RAD, self.steer + self.STEER_RAMP_RAD_S * dt)
        elif key_d and not key_a:
            self.steer = max(-self.MAX_STEER_RAD, self.steer - self.STEER_RAMP_RAD_S * dt)
        else:
            if self.steer > 0.0:
                self.steer = max(0.0, self.steer - self.STEER_RETURN_RAD_S * dt)
            elif self.steer < 0.0:
                self.steer = min(0.0, self.steer + self.STEER_RETURN_RAD_S * dt)

        # Speed-dependent steering reduction (emulates GTA SA high-speed stability)
        eff_steer = self.steer / (1.0 + 0.035 * abs(self.v))

        # Longitudinal dynamics
        drag = 0.012 * self.v * abs(self.v) + 0.35 * (1.0 if self.v > 0.1 else (-1.0 if self.v < -0.1 else 0.0))
        if key_w and not key_s:
            accel = 6.5 - drag
        elif key_s and not key_w:
            if self.v > 0.2:
                accel = -10.5 - drag
            else:
                accel = -3.8 - drag
        else:
            accel = -drag

        v_next = self.v + accel * dt
        if not key_s and self.v >= 0.0 and v_next < 0.0:
            v_next = 0.0
        self.v = clamp(v_next, -6.0, 38.0)

        # Bicycle kinematics
        self.yaw_rate = (self.v / self.WHEELBASE_M) * math.tan(eff_steer)
        self.heading = math.atan2(
            math.sin(self.heading + self.yaw_rate * dt),
            math.cos(self.heading + self.yaw_rate * dt),
        )
        self.x += self.v * math.cos(self.heading) * dt
        self.y += self.v * math.sin(self.heading) * dt

    def to_state(self) -> VehicleState:
        fx = math.cos(self.heading)
        fy = math.sin(self.heading)
        return VehicleState(
            in_vehicle=True,
            x=self.x,
            y=self.y,
            z=self.z,
            fx=fx,
            fy=fy,
            fz=0.0,
            heading=self.heading,
            speed_mps=abs(self.v),
            speed_kmh=abs(self.v) * 3.6,
            forward_speed_mps=self.v,
            yaw_rate=self.yaw_rate,
            steer_angle=self.steer,
            gas_pedal=0.0,
            brake_pedal=0.0,
        )


def run_closed_loop_sim(
    polyline: List[Point3D],
    cfg: AutopilotConfig,
    max_sim_s: float = 120.0,
    csv_out: Optional[str | Path] = None,
) -> SimulationResult:
    """Run controller + PWM modulator closed-loop against BicycleCarModel on a polyline."""
    if len(polyline) < 2:
        raise ValueError("Simulation polyline requires >= 2 points")

    p0, p1 = polyline[0], polyline[1]
    init_heading = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    car = BicycleCarModel(p0[0], p0[1], p0[2], init_heading, speed_mps=0.0)

    tracker = RouteTracker(polyline)
    ctrl = CenterlineController(cfg)
    pwm = KeyboardPulseModulator(cfg)

    dt = 1.0 / cfg.loop_hz
    total_steps = int(max_sim_s * cfg.loop_hz)
    ctrl_period_ticks = max(1, cfg.loop_hz // 30)

    ctes: List[float] = []
    speeds: List[float] = []
    steer_signs: List[int] = []

    logger = TelemetryLogger(csv_out) if csv_out else None
    arrived = False
    remaining_m = tracker.total_length_m
    last_cmd = ControlCommand(0.0, 0.0, cfg.cruise_speed_kmh, False)
    last_track = tracker.update(car.to_state(), cfg)

    t_wall_0 = time.perf_counter()
    steps_run = 0

    try:
        for tick in range(total_steps):
            sim_t = tick * dt
            state = car.to_state()
            if tick % ctrl_period_ticks == 0:
                last_track = tracker.update(state, cfg)
                car.z = last_track.road_z
                last_cmd = ctrl.compute(state, last_track, dt * ctrl_period_ticks)
                remaining_m = last_track.remaining_m
                if last_track.arrived:
                    arrived = True
                    steps_run = tick + 1
                    break

            keys = pwm.step(last_cmd.u_steer, last_cmd.u_throttle, sim_t)
            car.step(keys.key_a, keys.key_d, keys.key_w, keys.key_s, dt)

            ctes.append(last_track.cte_m)
            speeds.append(state.speed_kmh)
            if keys.key_a and not keys.key_d:
                steer_signs.append(1)
            elif keys.key_d and not keys.key_a:
                steer_signs.append(-1)

            if logger is not None and (tick % ctrl_period_ticks == 0):
                logger.log_row(
                    timestamp=sim_t,
                    x=state.x,
                    y=state.y,
                    z=state.z,
                    heading=state.heading,
                    speed_kmh=state.speed_kmh,
                    target_kmh=last_cmd.target_kmh,
                    yaw_rate=state.yaw_rate,
                    cte_m=last_track.cte_m,
                    alpha_rad=last_track.alpha_rad,
                    curvature=last_track.curvature,
                    u_steer=last_cmd.u_steer,
                    u_throttle=last_cmd.u_throttle,
                    key_a=keys.key_a,
                    key_d=keys.key_d,
                    key_w=keys.key_w,
                    key_s=keys.key_s,
                    game_steer_angle=state.steer_angle,
                )
            steps_run = tick + 1
    finally:
        if logger is not None:
            logger.close()

    wall_ms = (time.perf_counter() - t_wall_0) * 1000.0
    n = max(1, len(ctes))
    abs_ctes = sorted(abs(c) for c in ctes) if ctes else [0.0]
    rms_cte = math.sqrt(sum(c * c for c in ctes) / n)
    max_cte = abs_ctes[-1]
    p95_cte = abs_ctes[min(len(abs_ctes) - 1, int(0.95 * (len(abs_ctes) - 1)))]

    flips = sum(1 for i in range(1, len(steer_signs)) if steer_signs[i] != steer_signs[i - 1])
    sim_duration = max(1e-3, steps_run * dt)

    return SimulationResult(
        arrived=arrived,
        sim_time_s=steps_run * dt,
        steps=steps_run,
        rms_cte_m=rms_cte,
        max_cte_m=max_cte,
        p95_cte_m=p95_cte,
        steer_flip_hz=flips / sim_duration,
        avg_speed_kmh=sum(speeds) / n if speeds else 0.0,
        avg_tick_ms=wall_ms / max(1, steps_run),
        remaining_m=remaining_m,
    )

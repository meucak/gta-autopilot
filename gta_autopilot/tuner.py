"""Offline rule-based + simulator coordinate-search parameter tuner."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Tuple

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.road_graph import Point3D
from gta_autopilot.sim import SimulationResult, run_closed_loop_sim
from gta_autopilot.telemetry import RunMetrics


@dataclass(frozen=True, slots=True)
class TuningAdvice:
    """Recommended parameter adjustments derived from telemetry metrics."""

    recommended_changes: Dict[str, float]
    notes: List[str]


def suggest_tuning(metrics: RunMetrics, cfg: AutopilotConfig) -> TuningAdvice:
    """Diagnose oscillations, wide turns, or speed errors from RunMetrics."""
    changes: Dict[str, float] = {}
    notes: List[str] = []

    if metrics.steer_flip_hz > 3.5:
        changes["k_yaw_damp"] = round(min(0.9, cfg.k_yaw_damp * 1.25), 3)
        changes["pwm_steer_period_ms"] = round(min(220.0, cfg.pwm_steer_period_ms + 20.0), 1)
        changes["pwm_steer_deadzone"] = round(min(0.15, cfg.pwm_steer_deadzone + 0.02), 3)
        notes.append(
            f"High steering flip rate ({metrics.steer_flip_hz:.1f} Hz): "
            "increase yaw damping, widen PWM period, and raise deadzone."
        )

    if metrics.rms_cte_m > 2.0 or metrics.max_cte_m > 5.0:
        changes["k_cte"] = round(min(0.85, cfg.k_cte * 1.20), 3)
        changes["k_heading"] = round(min(2.2, cfg.k_heading * 1.10), 3)
        if metrics.max_cte_m > 5.0:
            changes["max_lat_accel_mps2"] = round(max(4.5, cfg.max_lat_accel_mps2 * 0.90), 2)
        notes.append(
            f"High centerline error (RMS={metrics.rms_cte_m:.2f}m, Max={metrics.max_cte_m:.2f}m): "
            "increase CTE/heading gain and tighten corner speed limit."
        )

    if metrics.mean_speed_err_kmh > 8.0:
        changes["pwm_throttle_min_pulse_ms"] = round(
            min(70.0, cfg.pwm_throttle_min_pulse_ms + 10.0), 1
        )
        notes.append(
            f"Speed tracking lag ({metrics.mean_speed_err_kmh:.1f} km/h): "
            "increase throttle minimum pulse width."
        )

    if not notes:
        notes.append("Metrics are within nominal bounds; no parameter adjustments needed.")

    return TuningAdvice(recommended_changes=changes, notes=notes)


def _score_sim(res: SimulationResult) -> float:
    penalty = 0.0 if res.arrived else 25.0
    return res.rms_cte_m + 0.18 * res.max_cte_m + 0.05 * res.steer_flip_hz + penalty


def tune_in_simulator(
    polylines: List[List[Point3D]],
    base_cfg: AutopilotConfig,
    max_sim_s: float = 150.0,
) -> Tuple[AutopilotConfig, float, float]:
    """Run coordinate search in the bicycle simulator to refine controller & PWM gains."""

    def eval_cfg(c: AutopilotConfig) -> float:
        c.validate()
        scores = [
            _score_sim(run_closed_loop_sim(poly, c, max_sim_s=max_sim_s))
            for poly in polylines
        ]
        return sum(scores) / len(scores)

    baseline = eval_cfg(base_cfg)
    best_cfg = base_cfg
    best_score = baseline

    grid: List[Tuple[str, List[float]]] = [
        ("k_heading", [1.20, 1.45, 1.70, 1.95]),
        ("k_cte", [0.25, 0.35, 0.50, 0.65]),
        ("k_yaw_damp", [0.20, 0.35, 0.50]),
        ("lookahead_speed_gain", [0.65, 0.85, 1.05]),
        ("pwm_steer_period_ms", [110.0, 140.0, 170.0]),
    ]

    for param, candidates in grid:
        for val in candidates:
            cand = replace(best_cfg, **{param: val})
            try:
                sc = eval_cfg(cand)
            except ValueError:
                continue
            if sc < best_score - 1e-4:
                best_score = sc
                best_cfg = cand

    return best_cfg, baseline, best_score

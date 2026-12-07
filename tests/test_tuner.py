"""Tests for CSV telemetry logging, run analysis, and parameter tuner."""

from __future__ import annotations

from pathlib import Path

import pytest

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.telemetry import TELEMETRY_FIELDS, TelemetryLogger, analyze_run
from gta_autopilot.tuner import suggest_tuning


def test_telemetry_logger_and_run_analysis(tmp_path: Path) -> None:
    csv_path = tmp_path / "run.csv"
    with TelemetryLogger(csv_path) as logger:
        for i in range(60):
            t = i / 30.0
            cte = 1.5 if i % 2 == 0 else -1.5
            key_a = i % 2 == 0
            key_d = not key_a
            logger.log_row(
                timestamp=t,
                x=float(i),
                y=cte,
                z=10.0,
                heading=0.0,
                speed_kmh=45.0,
                target_kmh=50.0,
                yaw_rate=0.0,
                cte_m=cte,
                alpha_rad=0.05,
                curvature=0.01,
                u_steer=0.3 if key_a else -0.3,
                u_throttle=0.4,
                key_a=key_a,
                key_d=key_d,
                key_w=True,
                key_s=False,
                game_steer_angle=0.1,
            )

    header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header == list(TELEMETRY_FIELDS)

    metrics = analyze_run(csv_path)
    assert metrics.total_samples == 60
    assert metrics.rms_cte_m == pytest.approx(1.5)
    assert metrics.max_cte_m == pytest.approx(1.5)
    assert metrics.mean_speed_err_kmh == pytest.approx(5.0)
    assert metrics.steer_flip_hz > 10.0

    cfg = AutopilotConfig()
    advice = suggest_tuning(metrics, cfg)
    assert "k_yaw_damp" in advice.recommended_changes or "pwm_steer_period_ms" in advice.recommended_changes
    assert len(advice.notes) >= 1

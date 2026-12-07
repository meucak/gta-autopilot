"""CSV telemetry logger and quantitative run metrics analyzer."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, List, Optional

TELEMETRY_FIELDS = (
    "timestamp",
    "x",
    "y",
    "z",
    "heading",
    "speed_kmh",
    "target_kmh",
    "yaw_rate",
    "cte_m",
    "alpha_rad",
    "curvature",
    "u_steer",
    "u_throttle",
    "key_a",
    "key_d",
    "key_w",
    "key_s",
    "game_steer_angle",
)


@dataclass(frozen=True, slots=True)
class RunMetrics:
    """Summary metrics computed from a recorded telemetry CSV run."""

    total_samples: int
    duration_s: float
    rms_cte_m: float
    max_cte_m: float
    p95_cte_m: float
    steer_flip_hz: float
    mean_speed_err_kmh: float
    composite_score: float


class TelemetryLogger:
    """Buffered CSV writer for autopilot driving telemetry."""

    def __init__(self, path: str | Path, flush_every: int = 30) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._flush_every = max(1, flush_every)
        self._fh = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(TELEMETRY_FIELDS)
        self._count = 0

    def log_row(
        self,
        *,
        timestamp: float,
        x: float,
        y: float,
        z: float,
        heading: float,
        speed_kmh: float,
        target_kmh: float,
        yaw_rate: float,
        cte_m: float,
        alpha_rad: float,
        curvature: float,
        u_steer: float,
        u_throttle: float,
        key_a: bool,
        key_d: bool,
        key_w: bool,
        key_s: bool,
        game_steer_angle: float,
    ) -> None:
        self._writer.writerow(
            (
                f"{timestamp:.4f}",
                f"{x:.3f}",
                f"{y:.3f}",
                f"{z:.3f}",
                f"{heading:.4f}",
                f"{speed_kmh:.2f}",
                f"{target_kmh:.2f}",
                f"{yaw_rate:.4f}",
                f"{cte_m:.3f}",
                f"{alpha_rad:.4f}",
                f"{curvature:.5f}",
                f"{u_steer:.3f}",
                f"{u_throttle:.3f}",
                int(key_a),
                int(key_d),
                int(key_w),
                int(key_s),
                f"{game_steer_angle:.4f}",
            )
        )
        self._count += 1
        if self._count % self._flush_every == 0:
            self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()

    def __enter__(self) -> TelemetryLogger:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def analyze_run(csv_path: str | Path) -> RunMetrics:
    """Compute tracking quality, oscillation rate, and speed error from a CSV log."""
    p = Path(csv_path)
    timestamps: List[float] = []
    ctes: List[float] = []
    speed_errs: List[float] = []
    steer_signs: List[int] = []

    with open(p, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            timestamps.append(float(row["timestamp"]))
            ctes.append(float(row["cte_m"]))
            speed_errs.append(abs(float(row["target_kmh"]) - float(row["speed_kmh"])))
            ka = int(row["key_a"])
            kd = int(row["key_d"])
            if ka and not kd:
                steer_signs.append(1)
            elif kd and not ka:
                steer_signs.append(-1)

    n = len(ctes)
    if n == 0:
        raise ValueError(f"Telemetry CSV has no rows: {p}")

    duration_s = max(1e-3, timestamps[-1] - timestamps[0]) if n > 1 else 1.0
    abs_ctes = sorted(abs(c) for c in ctes)
    rms_cte = math.sqrt(sum(c * c for c in ctes) / n)
    max_cte = abs_ctes[-1]
    p95_idx = min(n - 1, int(math.floor(0.95 * (n - 1))))
    p95_cte = abs_ctes[p95_idx]

    flips = 0
    for i in range(1, len(steer_signs)):
        if steer_signs[i] != steer_signs[i - 1]:
            flips += 1
    steer_flip_hz = flips / duration_s
    mean_speed_err = sum(speed_errs) / n

    # Lower score is better: prioritize lane keeping, penalize excessive flips & speed miss.
    composite = rms_cte + 0.18 * max_cte + 0.08 * steer_flip_hz + 0.03 * mean_speed_err

    return RunMetrics(
        total_samples=n,
        duration_s=duration_s,
        rms_cte_m=rms_cte,
        max_cte_m=max_cte,
        p95_cte_m=p95_cte,
        steer_flip_hz=steer_flip_hz,
        mean_speed_err_kmh=mean_speed_err,
        composite_score=composite,
    )

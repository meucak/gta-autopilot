"""Typed configuration loader, validator, and saver for gta-autopilot."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
import sys
from typing import Any


@dataclass
class AutopilotConfig:
    """Configuration parameters for road graph, controller, PWM, and safety."""

    paths_dir: str = "/home/toshi/Games/GTA San Andreas/data/Paths"
    loop_hz: int = 60

    cruise_speed_kmh: float = 158.0
    highway_cruise_speed_kmh: float = 215.0
    min_corner_speed_kmh: float = 46.0
    max_lat_accel_mps2: float = 9.6

    lookahead_min_m: float = 5.5
    lookahead_max_m: float = 28.0
    lookahead_speed_gain: float = 0.42

    k_heading: float = 1.95
    k_cte: float = 0.95
    k_yaw_damp: float = 0.12
    speed_steer_damp: float = 0.024

    pwm_steer_period_ms: float = 230.0
    pwm_steer_min_pulse_ms: float = 92.0
    pwm_steer_deadzone: float = 0.165
    pwm_steer_full_hold: float = 0.44

    pwm_throttle_period_ms: float = 180.0
    pwm_throttle_min_pulse_ms: float = 35.0
    speed_hysteresis_low_kmh: float = 3.0
    speed_hysteresis_high_kmh: float = 26.0
    throttle_switch_cooldown_s: float = 0.18

    off_route_reroute_m: float = 35.0
    waypoint_arrival_m: float = 18.0

    stuck_speed_kmh: float = 2.0
    stuck_timeout_s: float = 2.0
    stuck_reverse_s: float = 0.85

    lane_mode: str = "right"
    right_lane_offset_m: float = 2.4
    oneway_multilane_offset_m: float = 1.6
    avoid_freeways: bool = True
    freeway_penalty: float = 90.0

    traffic_avoidance: bool = True
    dodge_enabled: bool = True
    dodge_trigger_dist_m: float = 26.0
    dodge_trigger_ttc_s: float = 1.45
    dodge_lateral_offset_m: float = 3.3
    twoway_overtake_enabled: bool = True
    twoway_overtake_max_lead_kmh: float = 42.0
    twoway_overtake_offset_m: float = 3.5
    follow_min_gap_m: float = 7.0
    follow_time_headway_s: float = 0.85
    follow_emergency_gap_m: float = 6.0

    handbrake_drift_enabled: bool = True
    handbrake_min_speed_kmh: float = 52.0
    handbrake_alpha_rad: float = 0.36
    handbrake_max_yaw_rate: float = 1.45
    handbrake_pulse_s: float = 0.42
    handbrake_cooldown_s: float = 0.85

    bike_cruise_speed_kmh: float = 240.0
    bike_min_corner_speed_kmh: float = 60.0
    bike_right_lane_offset_m: float = 2.2

    heli_cruise_speed_kmh: float = 130.0
    heli_min_altitude_m: float = 125.0
    plane_cruise_speed_kmh: float = 230.0
    plane_min_altitude_m: float = 175.0
    aircraft_terrain_clearance_m: float = 65.0
    aircraft_obstacle_clearance_m: float = 55.0
    aircraft_restricted_margin_m: float = 140.0
    flight_pwm_period_ms: float = 130.0
    flight_pwm_min_pulse_ms: float = 30.0
    aircraft_auto_land_at_waypoint: bool = True
    plane_runway_search_radius_m: float = 950.0
    plane_road_strip_search_m: float = 550.0
    plane_road_strip_min_length_m: float = 150.0

    drift_mode_default: bool = False
    drift_cruise_speed_kmh: float = 88.0
    drift_entry_min_kmh: float = 40.0
    drift_entry_max_kmh: float = 88.0
    drift_trigger_alpha_rad: float = 0.24
    drift_trigger_curvature: float = 0.018
    drift_init_max_s: float = 0.55
    drift_init_slip_rad: float = 0.16
    drift_min_slip_rad: float = 0.24
    drift_max_slip_rad: float = 0.50
    drift_spinout_slip_rad: float = 0.68
    drift_k_slip: float = 2.85
    drift_k_yaw: float = 0.45
    drift_k_cte: float = 0.20
    drift_cooldown_s: float = 0.70
    drift_pwm_steer_period_ms: float = 110.0
    drift_pwm_steer_min_pulse_ms: float = 28.0

    paused_poll_hz: int = 10
    require_game_focus: bool = True
    log_dir: str = "logs"

    def validate(self) -> None:
        """Validate ranges and physical consistency of configuration fields."""
        if self.loop_hz < 10 or self.loop_hz > 240:
            raise ValueError(f"loop_hz must be in [10, 240], got {self.loop_hz}")
        if self.min_corner_speed_kmh <= 0 or self.cruise_speed_kmh < self.min_corner_speed_kmh:
            raise ValueError("cruise_speed_kmh must be >= min_corner_speed_kmh > 0")
        if self.highway_cruise_speed_kmh < self.cruise_speed_kmh:
            raise ValueError("highway_cruise_speed_kmh must be >= cruise_speed_kmh")
        if self.max_lat_accel_mps2 <= 0:
            raise ValueError("max_lat_accel_mps2 must be > 0")
        if self.lookahead_min_m <= 0 or self.lookahead_max_m < self.lookahead_min_m:
            raise ValueError("lookahead_max_m must be >= lookahead_min_m > 0")
        if not (0.0 <= self.pwm_steer_deadzone < self.pwm_steer_full_hold <= 1.0):
            raise ValueError("Must satisfy 0 <= pwm_steer_deadzone < pwm_steer_full_hold <= 1")
        if self.pwm_steer_min_pulse_ms <= 0 or self.pwm_steer_min_pulse_ms >= self.pwm_steer_period_ms:
            raise ValueError("pwm_steer_min_pulse_ms must be in (0, pwm_steer_period_ms)")
        if self.pwm_throttle_min_pulse_ms <= 0 or self.pwm_throttle_min_pulse_ms >= self.pwm_throttle_period_ms:
            raise ValueError("pwm_throttle_min_pulse_ms must be in (0, pwm_throttle_period_ms)")
        if self.off_route_reroute_m <= 0 or self.waypoint_arrival_m <= 0:
            raise ValueError("Distance thresholds must be > 0")
        if self.lane_mode not in ("right", "center"):
            raise ValueError(f"lane_mode must be 'right' or 'center', got {self.lane_mode!r}")
        if self.right_lane_offset_m < 0 or self.oneway_multilane_offset_m < 0 or self.freeway_penalty < 0:
            raise ValueError("Lane offsets and freeway_penalty must be >= 0")
        if self.follow_emergency_gap_m <= 0 or self.follow_min_gap_m < self.follow_emergency_gap_m:
            raise ValueError("follow_min_gap_m must be >= follow_emergency_gap_m > 0")
        if self.follow_time_headway_s < 0 or self.paused_poll_hz < 1:
            raise ValueError("follow_time_headway_s must be >= 0 and paused_poll_hz >= 1")
        if self.dodge_trigger_ttc_s < 0:
            raise ValueError("dodge_trigger_ttc_s must be >= 0")
        if self.heli_cruise_speed_kmh <= 0 or self.plane_cruise_speed_kmh <= 0:
            raise ValueError("Aircraft cruise speeds must be > 0")
        if self.heli_min_altitude_m <= 0 or self.plane_min_altitude_m <= 0:
            raise ValueError("Aircraft min altitudes must be > 0")
        if (
            self.aircraft_terrain_clearance_m <= 0
            or self.aircraft_obstacle_clearance_m <= 0
            or self.aircraft_restricted_margin_m < 0
        ):
            raise ValueError("Aircraft clearances must be > 0 and restricted margin >= 0")
        if self.flight_pwm_min_pulse_ms <= 0 or self.flight_pwm_min_pulse_ms >= self.flight_pwm_period_ms:
            raise ValueError("flight_pwm_min_pulse_ms must be in (0, flight_pwm_period_ms)")
        if (
            self.plane_runway_search_radius_m <= 0
            or self.plane_road_strip_search_m <= 0
            or self.plane_road_strip_min_length_m <= 0
        ):
            raise ValueError("Aircraft runway/road-strip search bounds must be > 0")
        if self.drift_entry_min_kmh <= 0 or self.drift_entry_max_kmh < self.drift_entry_min_kmh:
            raise ValueError("drift_entry_max_kmh must be >= drift_entry_min_kmh > 0")
        if not (0.0 < self.drift_init_slip_rad <= self.drift_min_slip_rad < self.drift_max_slip_rad < self.drift_spinout_slip_rad):
            raise ValueError("Drift slip thresholds must be strictly increasing positive angles")
        if (
            self.drift_pwm_steer_min_pulse_ms <= 0
            or self.drift_pwm_steer_min_pulse_ms >= self.drift_pwm_steer_period_ms
        ):
            raise ValueError("drift_pwm_steer_min_pulse_ms must be in (0, drift_pwm_steer_period_ms)")

    def to_dict(self) -> dict[str, Any]:
        """Return configuration as a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AutopilotConfig:
        """Build and validate AutopilotConfig from a mapping, ignoring unknown keys."""
        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}
        cfg = cls(**filtered)
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> AutopilotConfig:
        """Load configuration from a JSON file."""
        with open(path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        """Validate and persist configuration to JSON."""
        self.validate()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
            fh.write("\n")


def _has_nodes_dat(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    return (folder / "NODES0.DAT").exists() or (folder / "nodes0.dat").exists()


def resolve_paths_dir(configured: str) -> Path:
    """Resolve GTA San Andreas data/Paths folder across Linux and Windows."""
    cfg_path = Path(configured)
    if _has_nodes_dat(cfg_path):
        return cfg_path

    candidates: list[Path] = [Path.cwd() / "data" / "Paths"]
    if sys.platform == "win32":
        try:
            from gta_autopilot.memory import find_gta_sa_exe_dir_windows

            exe_dir = find_gta_sa_exe_dir_windows()
            if exe_dir is not None:
                candidates.insert(0, exe_dir / "data" / "Paths")
        except Exception:
            pass

        for drive in ("C:", "D:", "E:", "F:"):
            for rel in (
                "Games/GTA San Andreas",
                "Games/GTA_San_Andreas",
                "Program Files (x86)/Rockstar Games/GTA San Andreas",
                "Program Files/Rockstar Games/GTA San Andreas",
                "Program Files (x86)/Steam/steamapps/common/Grand Theft Auto San Andreas",
                "Program Files (x86)/Steam/steamapps/common/Grand Theft Auto San Andreas/data",
                "GTA San Andreas",
                "Grand Theft Auto San Andreas",
            ):
                base = Path(f"{drive}/{rel}")
                candidates.append(base if base.name.lower() == "paths" else base / "data" / "Paths")

        home = Path.home()
        for rel in (
            "Desktop/GTA San Andreas/data/Paths",
            "Desktop/Grand Theft Auto San Andreas/data/Paths",
            "Games/GTA San Andreas/data/Paths",
        ):
            candidates.append(home / rel)

    for cand in candidates:
        if _has_nodes_dat(cand):
            return cand
    return cfg_path

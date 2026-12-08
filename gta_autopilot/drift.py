"""Slip-angle drift controller (F9 Drift Mode) with GTA SA drivetrain profiling."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.controller import (
    CenterlineController,
    ControlCommand,
    LeadVehicleInfo,
    RouteTracker,
    TrackMetrics,
    clamp,
)
from gta_autopilot.memory import VehicleState


PHASE_ARMED = "ARMED"
PHASE_INITIATE = "INITIATE"
PHASE_SUSTAIN = "SUSTAIN"
PHASE_EXIT = "EXIT"


@dataclass(frozen=True, slots=True)
class VehicleHandling:
    """Decoded GTA SA handling.cfg parameters for drivetrain-aware drifting."""

    name: str
    drive_type: str = "R"  # 'F' (FWD), 'R' (RWD), '4' (AWD)
    mass: float = 1500.0
    traction_mult: float = 0.75
    traction_loss: float = 0.85
    steer_lock_deg: float = 35.0


_DEFAULT_HANDLING = VehicleHandling(name="DEFAULT")


def load_handling_db(paths_dir: str | Path) -> Dict[int, VehicleHandling]:
    """Load GTA SA model_id -> VehicleHandling from vehicles.ide and handling.cfg."""
    data_dir = Path(paths_dir).parent
    ide_path = data_dir / "vehicles.ide"
    cfg_path = data_dir / "handling.cfg"
    if not ide_path.exists() or not cfg_path.exists():
        return {}

    handling_by_name: Dict[str, VehicleHandling] = {}
    try:
        with open(cfg_path, "r", encoding="latin-1", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s or s[0] in (";", "#", "%", "^", "$", "!"):
                    continue
                cols = s.split()
                if len(cols) < 20:
                    continue
                name = cols[0].upper()
                try:
                    mass = float(cols[1])
                    t_mult = float(cols[9])
                    t_loss = float(cols[10])
                    drive = cols[15].upper()
                    steer_lock = float(cols[19])
                except ValueError:
                    continue
                if drive not in ("F", "R", "4"):
                    drive = "R"
                handling_by_name[name] = VehicleHandling(
                    name=name,
                    drive_type=drive,
                    mass=mass,
                    traction_mult=t_mult,
                    traction_loss=t_loss,
                    steer_lock_deg=steer_lock,
                )
    except OSError:
        return {}

    db: Dict[int, VehicleHandling] = {}
    in_cars = False
    try:
        with open(ide_path, "r", encoding="latin-1", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                low = s.lower()
                if low == "cars":
                    in_cars = True
                    continue
                if low == "end":
                    in_cars = False
                    continue
                if not in_cars:
                    continue
                parts = [p.strip() for p in s.split(",")]
                if len(parts) < 5:
                    continue
                try:
                    model_id = int(parts[0])
                except ValueError:
                    continue
                h_name = parts[4].upper()
                if h_name in handling_by_name:
                    db[model_id] = handling_by_name[h_name]
    except OSError:
        return {}
    return db


@dataclass(frozen=True, slots=True)
class DriftTelemetry:
    """Instantaneous state of the F9 drift state machine."""

    phase: str = PHASE_ARMED
    turn_dir: int = 0  # +1 = left turn, -1 = right turn, 0 = none
    slip_deg: float = 0.0
    target_slip_deg: float = 0.0
    drift_time_s: float = 0.0
    total_drift_s: float = 0.0
    active_countersteer: bool = False
    drive_type: str = "R"


def signed_upcoming_curvature(
    tracker: RouteTracker,
    s_car: float,
    lookahead_m: float = 34.0,
) -> float:
    """Return signed curvature (+ left turn, - right turn) over the upcoming road window."""
    p0 = tracker._point_at_arc(s_car + 2.0)
    p1 = tracker._point_at_arc(s_car + 0.5 * lookahead_m)
    p2 = tracker._point_at_arc(s_car + lookahead_m)

    ax, ay = p1[0] - p0[0], p1[1] - p0[1]
    bx, by = p2[0] - p1[0], p2[1] - p1[1]
    cx, cy = p2[0] - p0[0], p2[1] - p0[1]
    la = math.hypot(ax, ay)
    lb = math.hypot(bx, by)
    lc = math.hypot(cx, cy)
    denom = la * lb * lc
    if denom < 1e-6:
        return 0.0
    cross = ax * by - ay * bx
    return (2.0 * cross) / denom


class DriftController:
    """4-phase slip-angle drift state machine with FWD/RWD/4WD adaptation."""

    def __init__(
        self,
        cfg: AutopilotConfig,
        handling_db: Optional[Dict[int, VehicleHandling]] = None,
    ) -> None:
        self.cfg = cfg
        self.handling_db: Dict[int, VehicleHandling] = (
            handling_db if handling_db is not None else load_handling_db(cfg.paths_dir)
        )
        self._approach_ctrl = CenterlineController(self._make_approach_cfg(cfg))
        self._phase: str = PHASE_ARMED
        self._turn_dir: int = 0
        self._phase_time_s: float = 0.0
        self._low_slip_s: float = 0.0
        self._cooldown_s: float = 0.0
        self._feather_rem_s: float = 0.0
        self._feather_cd_s: float = 0.0
        self._total_drift_s: float = 0.0
        self._drift_events: int = 0

    @staticmethod
    def _make_approach_cfg(cfg: AutopilotConfig) -> AutopilotConfig:
        return replace(
            cfg,
            cruise_speed_kmh=min(cfg.cruise_speed_kmh, cfg.drift_cruise_speed_kmh),
            min_corner_speed_kmh=30.0,
            max_lat_accel_mps2=7.4,
            speed_hysteresis_low_kmh=8.0,
            speed_hysteresis_high_kmh=22.0,
            throttle_switch_cooldown_s=0.40,
            handbrake_drift_enabled=False,
        )

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def drift_events(self) -> int:
        return self._drift_events

    def handling_for(self, model_id: int) -> VehicleHandling:
        return self.handling_db.get(model_id, _DEFAULT_HANDLING)

    def update_config(self, cfg: AutopilotConfig) -> None:
        self.cfg = cfg
        self._approach_ctrl.cfg = self._make_approach_cfg(cfg)

    def reset(self) -> None:
        self._approach_ctrl.reset()
        self._phase = PHASE_ARMED
        self._turn_dir = 0
        self._phase_time_s = 0.0
        self._low_slip_s = 0.0
        self._cooldown_s = 0.0
        self._feather_rem_s = 0.0
        self._feather_cd_s = 0.0

    def _enter_exit(self) -> None:
        self._phase = PHASE_EXIT
        self._phase_time_s = 0.0
        self._low_slip_s = 0.0
        self._feather_rem_s = 0.0
        self._feather_cd_s = 0.0

    def compute(
        self,
        state: VehicleState,
        track: TrackMetrics,
        tracker: RouteTracker,
        dt_s: float,
        slow_for_arrival: bool = True,
        lead: Optional[LeadVehicleInfo] = None,
    ) -> Tuple[ControlCommand, DriftTelemetry]:
        """Compute control command and drift telemetry for one control tick."""
        dt = max(0.0, dt_s)
        cfg = self.cfg
        beta = state.slip_angle_rad
        slip_deg = math.degrees(beta)
        handling = self.handling_for(state.model_id)
        drive_type = handling.drive_type

        if state.is_bike or state.is_aircraft:
            self.reset()
            cmd = self._approach_ctrl.compute(state, track, dt, slow_for_arrival=slow_for_arrival, lead=lead)
            return cmd, DriftTelemetry(
                phase=PHASE_ARMED,
                slip_deg=slip_deg,
                total_drift_s=self._total_drift_s,
                drive_type=drive_type,
            )

        if self._cooldown_s > 0.0:
            self._cooldown_s = max(0.0, self._cooldown_s - dt)

        signed_curv = signed_upcoming_curvature(tracker, track.progress_m, lookahead_m=32.0)

        lead_close = bool(
            lead is not None
            and lead.detected
            and lead.distance_m < max(12.0, cfg.follow_emergency_gap_m + 0.20 * state.speed_mps)
        )
        if lead_close and self._phase in (PHASE_INITIATE, PHASE_SUSTAIN):
            self._phase = PHASE_ARMED
            self._turn_dir = 0
            self._cooldown_s = cfg.drift_cooldown_s
            cmd = self._approach_ctrl.compute(state, track, dt, slow_for_arrival=slow_for_arrival, lead=lead)
            return cmd, DriftTelemetry(
                phase=PHASE_ARMED,
                slip_deg=slip_deg,
                total_drift_s=self._total_drift_s,
                drive_type=drive_type,
            )

        if self._phase == PHASE_ARMED:
            base_cmd = self._approach_ctrl.compute(
                state, track, dt, slow_for_arrival=slow_for_arrival, lead=lead
            )
            if base_cmd.reversing:
                return base_cmd, DriftTelemetry(
                    phase=PHASE_ARMED,
                    slip_deg=slip_deg,
                    total_drift_s=self._total_drift_s,
                    drive_type=drive_type,
                )

            safe_traffic = lead is None or not lead.detected or lead.distance_m >= 24.0
            if (
                drive_type == "F"
                and safe_traffic
                and (not slow_for_arrival or track.remaining_m > 55.0)
                and state.speed_kmh < 76.0
                and abs(track.cte_m) < 4.5
                and (abs(track.alpha_rad) >= 0.16 or abs(signed_curv) >= 0.014)
            ):
                base_cmd = ControlCommand(
                    u_steer=base_cmd.u_steer,
                    u_throttle=1.0,
                    target_kmh=max(base_cmd.target_kmh, 76.0),
                    reversing=False,
                    handbrake=False,
                    dodge_offset_m=base_cmd.dodge_offset_m,
                )

            trigger_alpha = abs(track.alpha_rad) >= cfg.drift_trigger_alpha_rad
            trigger_curve = (
                abs(signed_curv) >= cfg.drift_trigger_curvature
                and abs(track.alpha_rad) >= 0.14
                and (signed_curv * track.alpha_rad) > 0.0
            )
            can_initiate = (
                self._cooldown_s <= 0.0
                and safe_traffic
                and abs(beta) < 0.22
                and (not slow_for_arrival or track.remaining_m > 45.0)
                and cfg.drift_entry_min_kmh <= state.speed_kmh <= cfg.drift_entry_max_kmh
                and (trigger_alpha or trigger_curve)
            )
            if can_initiate:
                turn_dir = 1 if track.alpha_rad >= 0.0 else -1
                self._phase = PHASE_INITIATE
                self._turn_dir = turn_dir
                self._phase_time_s = 0.0
                self._low_slip_s = 0.0
                self._drift_events += 1
            else:
                return base_cmd, DriftTelemetry(
                    phase=PHASE_ARMED,
                    slip_deg=slip_deg,
                    total_drift_s=self._total_drift_s,
                    drive_type=drive_type,
                )

        if self._phase == PHASE_INITIATE:
            self._phase_time_s += dt
            turn_dir = self._turn_dir
            inward_slip = -turn_dir * beta
            inward_yaw = turn_dir * state.yaw_rate

            if drive_type == "F":
                kick_dur = 0.36
            elif handling.traction_mult <= 0.70:
                kick_dur = 0.24
            else:
                kick_dur = 0.28

            if inward_slip >= cfg.drift_init_slip_rad or inward_yaw >= 0.90:
                self._phase = PHASE_SUSTAIN
                self._phase_time_s = 0.0
                self._low_slip_s = 0.0
                self._feather_rem_s = 0.0
                self._feather_cd_s = 0.35 if drive_type == "F" else 0.45
            elif inward_slip < -0.22 or self._phase_time_s >= cfg.drift_init_max_s or state.speed_kmh < 25.0:
                self._phase = PHASE_ARMED
                self._turn_dir = 0
                self._cooldown_s = cfg.drift_cooldown_s
                cmd = self._approach_ctrl.compute(state, track, dt, slow_for_arrival=slow_for_arrival, lead=lead)
                return cmd, DriftTelemetry(
                    phase=PHASE_ARMED,
                    slip_deg=slip_deg,
                    total_drift_s=self._total_drift_s,
                    drive_type=drive_type,
                )
            else:
                hb_kick = self._phase_time_s < kick_dur
                if drive_type == "F":
                    # FWD telemetry: keep throttle pinned (W+Space) so speed does not die
                    init_throttle = 1.0
                    init_steer = float(turn_dir)
                else:
                    # RWD: brief weight transfer then power-over
                    init_throttle = 0.0 if self._phase_time_s < 0.14 else 0.75
                    init_steer = turn_dir * 0.96
                return (
                    ControlCommand(
                        u_steer=init_steer,
                        u_throttle=init_throttle,
                        target_kmh=cfg.drift_cruise_speed_kmh,
                        reversing=False,
                        handbrake=hb_kick,
                    ),
                    DriftTelemetry(
                        phase=PHASE_INITIATE,
                        turn_dir=turn_dir,
                        slip_deg=slip_deg,
                        target_slip_deg=math.degrees(-turn_dir * cfg.drift_min_slip_rad),
                        drift_time_s=self._phase_time_s,
                        total_drift_s=self._total_drift_s,
                        active_countersteer=False,
                        drive_type=drive_type,
                    ),
                )

        if self._phase == PHASE_SUSTAIN:
            self._phase_time_s += dt
            self._total_drift_s += dt
            turn_dir = self._turn_dir
            inward_slip = -turn_dir * beta
            inward_yaw = turn_dir * state.yaw_rate

            # Check S-curve transition
            if (
                self._phase_time_s > 0.45
                and track.alpha_rad * turn_dir < -cfg.drift_trigger_alpha_rad * 1.15
                and inward_slip < (0.22 if drive_type == "F" else 0.20)
            ):
                self._turn_dir = -turn_dir
                self._phase = PHASE_INITIATE
                self._phase_time_s = 0.0
                self._drift_events += 1
                return (
                    ControlCommand(
                        u_steer=float(self._turn_dir) if drive_type == "F" else (self._turn_dir * 0.95),
                        u_throttle=1.0 if drive_type == "F" else 0.25,
                        target_kmh=cfg.drift_cruise_speed_kmh,
                        reversing=False,
                        handbrake=True,
                    ),
                    DriftTelemetry(
                        phase=PHASE_INITIATE,
                        turn_dir=self._turn_dir,
                        slip_deg=slip_deg,
                        target_slip_deg=math.degrees(-self._turn_dir * cfg.drift_min_slip_rad),
                        drift_time_s=0.0,
                        total_drift_s=self._total_drift_s,
                        active_countersteer=False,
                        drive_type=drive_type,
                    ),
                )

            if inward_slip < 0.08:
                self._low_slip_s += dt
            else:
                self._low_slip_s = 0.0

            corner_done = (
                self._phase_time_s > 0.35
                and abs(track.alpha_rad) < 0.14
                and abs(signed_curv) < 0.011
            )
            wide_off_road = abs(track.cte_m) > 7.0 and (turn_dir * track.cte_m) < -2.5
            low_slip_limit = 0.42 if drive_type == "F" else 0.38
            if corner_done or wide_off_road or state.speed_kmh < 22.0 or self._low_slip_s > low_slip_limit:
                self._enter_exit()
            else:
                curve_mag = max(abs(signed_curv), abs(track.alpha_rad) / 26.0)
                min_slip = max(cfg.drift_min_slip_rad, 0.36) if drive_type == "F" else cfg.drift_min_slip_rad
                max_slip = max(cfg.drift_max_slip_rad, 0.66) if drive_type == "F" else cfg.drift_max_slip_rad
                beta_mag = clamp(min_slip + (curve_mag - 0.015) * 3.8, min_slip, max_slip)

                cte_signed = turn_dir * track.cte_m
                beta_des = -turn_dir * beta_mag
                yaw_des = turn_dir * clamp(
                    state.speed_mps * max(abs(signed_curv), 0.028),
                    0.45,
                    1.38 if drive_type == "F" else 1.32,
                )

                if self._feather_cd_s > 0.0:
                    self._feather_cd_s = max(0.0, self._feather_cd_s - dt)

                handbrake = False
                spin_slip = 0.92 if drive_type == "F" else cfg.drift_spinout_slip_rad
                spin_yaw = 2.45 if drive_type == "F" else 2.20

                if abs(beta) >= spin_slip or inward_yaw > spin_yaw:
                    self._feather_rem_s = 0.0
                    u_steer = float(-turn_dir)
                    u_throttle = 0.0
                    countersteer = True
                elif self._feather_rem_s > 0.0:
                    self._feather_rem_s = max(0.0, self._feather_rem_s - dt)
                    if self._feather_rem_s == 0.0:
                        self._feather_cd_s = 0.40 if drive_type == "F" else 0.50
                    handbrake = True
                    u_steer = turn_dir * (0.90 if drive_type == "F" else 0.75)
                    u_throttle = 1.0 if drive_type == "F" else 0.0
                    countersteer = False
                elif (
                    drive_type == "F"
                    and self._feather_cd_s <= 0.0
                    and abs(track.alpha_rad) > 0.22
                    and abs(track.cte_m) < 3.5
                    and state.speed_kmh > 42.0
                    and inward_slip < 0.16
                    and inward_yaw < 0.85
                    and cte_signed > -2.0
                ):
                    # FWD cars re-grip under W: short W+Space kick keeps tail out
                    self._feather_rem_s = 0.18
                    handbrake = True
                    u_steer = turn_dir * 0.90
                    u_throttle = 1.0
                    countersteer = False
                elif (
                    drive_type != "F"
                    and self._feather_cd_s <= 0.0
                    and abs(track.alpha_rad) > 0.28
                    and abs(track.cte_m) < 2.2
                    and state.speed_kmh > 42.0
                    and inward_slip < 0.08
                    and inward_yaw < 0.75
                    and cte_signed > -1.2
                ):
                    self._feather_rem_s = 0.12
                    handbrake = True
                    u_steer = turn_dir * 0.75
                    u_throttle = 0.0
                    countersteer = False
                else:
                    u_steer = clamp(
                        cfg.drift_k_slip * (beta - beta_des)
                        - cfg.drift_k_yaw * (state.yaw_rate - yaw_des)
                        - cfg.drift_k_cte * math.atan2(track.cte_m, max(state.speed_mps, 4.0)),
                        -1.0,
                        1.0,
                    )
                    countersteer = (u_steer * turn_dir) < -0.08

                    if drive_type == "F":
                        # FWD slides require near-continuous full throttle (95.8% W in user telemetry)
                        if cte_signed < -3.0 or state.speed_kmh > 95.0:
                            u_throttle = 0.0
                        else:
                            u_throttle = 1.0
                    else:
                        if cte_signed < -2.2 or state.speed_kmh > 72.0:
                            u_throttle = 0.0
                        elif inward_slip < beta_mag - 0.05 and state.speed_kmh < 68.0:
                            u_throttle = 1.0
                        elif inward_slip > beta_mag + 0.12:
                            u_throttle = 0.0
                        else:
                            u_throttle = clamp(0.58 + 0.020 * (60.0 - state.speed_kmh), 0.20, 0.85)

                return (
                    ControlCommand(
                        u_steer=u_steer,
                        u_throttle=u_throttle,
                        target_kmh=cfg.drift_cruise_speed_kmh,
                        reversing=False,
                        handbrake=handbrake,
                    ),
                    DriftTelemetry(
                        phase=PHASE_SUSTAIN,
                        turn_dir=turn_dir,
                        slip_deg=slip_deg,
                        target_slip_deg=math.degrees(beta_des),
                        drift_time_s=self._phase_time_s,
                        total_drift_s=self._total_drift_s,
                        active_countersteer=countersteer,
                        drive_type=drive_type,
                    ),
                )

        # PHASE_EXIT: unwind slip smoothly back into CenterlineController
        self._phase_time_s += dt
        base_cmd = self._approach_ctrl.compute(state, track, dt, slow_for_arrival=slow_for_arrival, lead=lead)
        if self._phase_time_s >= 0.45 or (abs(beta) < 0.08 and abs(state.yaw_rate) < 0.55):
            self._phase = PHASE_ARMED
            self._turn_dir = 0
            self._cooldown_s = cfg.drift_cooldown_s
            return base_cmd, DriftTelemetry(
                phase=PHASE_ARMED,
                slip_deg=slip_deg,
                total_drift_s=self._total_drift_s,
                drive_type=drive_type,
            )

        unwind_steer = clamp(base_cmd.u_steer + 1.15 * beta - 0.18 * state.yaw_rate, -1.0, 1.0)
        exit_thr = max(base_cmd.u_throttle, 0.55 if drive_type == "F" else 0.35) if abs(beta) < (0.25 if drive_type == "F" else 0.22) else 0.0
        return (
            ControlCommand(
                u_steer=unwind_steer,
                u_throttle=exit_thr,
                target_kmh=base_cmd.target_kmh,
                reversing=base_cmd.reversing,
                handbrake=False,
            ),
            DriftTelemetry(
                phase=PHASE_EXIT,
                turn_dir=self._turn_dir,
                slip_deg=slip_deg,
                target_slip_deg=0.0,
                drift_time_s=self._phase_time_s,
                total_drift_s=self._total_drift_s,
                active_countersteer=(unwind_steer * self._turn_dir < -0.08),
                drive_type=drive_type,
            ),
        )

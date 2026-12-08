"""CLI entrypoint and 60 Hz live/dry-run/probe/simulate/tune loops for gta-autopilot."""

from __future__ import annotations

import argparse
import atexit
from dataclasses import replace
from datetime import datetime
import math
from pathlib import Path
import signal
import sys
import tempfile
import time
from typing import Optional, Tuple

from gta_autopilot.config import AutopilotConfig, resolve_paths_dir
from gta_autopilot.controller import (
    CenterlineController,
    ControlCommand,
    LeadVehicleInfo,
    RouteTracker,
    TrackMetrics,
    detect_lead_vehicle,
)
from gta_autopilot.keyboard import DummyKeyboard, KeyboardDriver, XTestKeyboard, create_live_keyboard
from gta_autopilot.memory import GtaMemoryReader, MapWaypoint, VehicleState, find_gta_sa_pid
from gta_autopilot.drift import PHASE_INITIATE, PHASE_SUSTAIN, DriftController, DriftTelemetry
from gta_autopilot.drift_sim import run_drift_sim
from gta_autopilot.flight import FlightAutopilot, FlightCommand, TerrainGrid
from gta_autopilot.pwm import FlightPulseModulator, KeyState, KeyboardPulseModulator
from gta_autopilot.road_graph import NodeKey, RoadGraph
from gta_autopilot.sim import run_closed_loop_sim
from gta_autopilot.telemetry import TelemetryLogger, analyze_run
from gta_autopilot.tuner import suggest_tuning, tune_in_simulator

F8_REC_FLAG = Path(tempfile.gettempdir()) / "gta-autopilot-f8.rec"


class _StatusLedOverlay:
    """Top-left 3-LED click-through X11 status bar (F5, F9, F8): gray=off, blue=on."""

    DOT_SIZE = 9
    DOT_GAP = 5
    MARGIN_X = 6
    MARGIN_Y = 6
    COLOR_OFF = 0x555B66
    COLOR_ON = 0x2997FF

    def __init__(self, xdisp: object) -> None:
        from Xlib import X

        self._X = X
        self._display = xdisp
        screen = xdisp.screen()
        width = 3 * self.DOT_SIZE + 2 * self.DOT_GAP
        height = self.DOT_SIZE
        self._win = screen.root.create_window(
            self.MARGIN_X,
            self.MARGIN_Y,
            width,
            height,
            0,
            screen.root_depth,
            X.InputOutput,
            X.CopyFromParent,
            background_pixel=self.COLOR_OFF,
            override_redirect=True,
            event_mask=X.ExposureMask,
        )
        self._gc = self._win.create_gc(foreground=self.COLOR_OFF, background=self.COLOR_OFF)
        try:
            from Xlib.ext import shape as xshape

            if xdisp.has_extension("SHAPE"):
                pm = self._win.create_pixmap(width, height, 1)
                gc0 = pm.create_gc(foreground=0, background=0)
                pm.fill_rectangle(gc0, 0, 0, width, height)
                gc1 = pm.create_gc(foreground=1, background=0)
                for idx in range(3):
                    dx = idx * (self.DOT_SIZE + self.DOT_GAP)
                    pm.fill_arc(gc1, dx, 0, self.DOT_SIZE - 1, self.DOT_SIZE - 1, 0, 360 * 64)
                self._win.shape_mask(xshape.SO.Set, xshape.SK.Bounding, 0, 0, pm)
                self._win.shape_rectangles(xshape.SO.Set, xshape.SK.Input, X.Unsorted, 0, 0, [])
                gc0.free()
                gc1.free()
                pm.free()
        except Exception:
            pass

        self._states: Tuple[bool, bool, bool] = (False, False, False)
        self._visible: bool = False

    def _draw(self) -> None:
        for idx, active in enumerate(self._states):
            dx = idx * (self.DOT_SIZE + self.DOT_GAP)
            color = self.COLOR_ON if active else self.COLOR_OFF
            self._gc.change(foreground=color)
            self._win.fill_rectangle(self._gc, dx, 0, self.DOT_SIZE, self.DOT_SIZE)
        self._display.flush()

    def update(
        self,
        f5_on: bool,
        f9_on: bool,
        f8_on: bool,
        visible: bool = True,
        keep_top: bool = False,
    ) -> None:
        nxt = (bool(f5_on), bool(f9_on), bool(f8_on))
        if not visible:
            if self._visible:
                self._win.unmap()
                self._display.flush()
                self._visible = False
            while self._display.pending_events() > 0:
                self._display.next_event()
            return

        if not self._visible:
            self._states = nxt
            self._win.map()
            self._win.configure(stack_mode=self._X.Above)
            self._visible = True
            self._draw()
        elif nxt != self._states:
            self._states = nxt
            self._draw()

        # Drain pending Expose events without blocking
        while self._display.pending_events() > 0:
            ev = self._display.next_event()
            if ev.type == self._X.Expose:
                self._draw()
        if keep_top:
            self._win.configure(stack_mode=self._X.Above)
            self._display.flush()

    def close(self) -> None:
        try:
            self._gc.free()
            self._win.unmap()
            self._win.destroy()
            self._display.flush()
        except Exception:
            pass


def parse_target_xy(spec: str) -> Tuple[float, float]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected X,Y coordinates, got {spec!r}")
    try:
        return float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid X,Y coordinates: {spec!r}") from exc


def _build_route_tracker(
    graph: RoadGraph,
    state: VehicleState,
    goal_xy: Optional[Tuple[float, float]],
    cfg: AutopilotConfig,
) -> Tuple[Optional[RouteTracker], str]:
    start_key: NodeKey = graph.nearest_node(state.x, state.y, z=state.z, heading_rad=state.heading)
    if goal_xy is not None:
        goal_key = graph.nearest_node(goal_xy[0], goal_xy[1], z=None)
        keys = graph.astar_route(
            start_key,
            goal_key,
            avoid_freeways=cfg.avoid_freeways,
            freeway_penalty=cfg.freeway_penalty,
        )
        if len(keys) >= 2:
            poly, seg_lanes, seg_hwys = graph.shifted_route_with_meta(
                keys,
                lane_mode=cfg.lane_mode,
                right_lane_offset_m=cfg.right_lane_offset_m,
                oneway_multilane_offset_m=cfg.oneway_multilane_offset_m,
                smooth_corners=True,
            )
            return RouteTracker(poly, seg_fwd_lanes=seg_lanes, seg_is_highway=seg_hwys), "TARGET"
    keys = graph.free_cruise_path(
        start_key,
        state.heading,
        target_length_m=220.0,
        avoid_freeways=cfg.avoid_freeways,
    )
    if len(keys) >= 2:
        poly, seg_lanes, seg_hwys = graph.shifted_route_with_meta(
            keys,
            lane_mode=cfg.lane_mode,
            right_lane_offset_m=cfg.right_lane_offset_m,
            oneway_multilane_offset_m=cfg.oneway_multilane_offset_m,
            smooth_corners=True,
        )
        return RouteTracker(poly, seg_fwd_lanes=seg_lanes, seg_is_highway=seg_hwys), "CRUISE"
    return None, "NONE"


def run_probe(cfg: AutopilotConfig) -> int:
    """Read-only diagnostic probe for live GTA SA memory and road graph alignment."""
    paths_dir = resolve_paths_dir(cfg.paths_dir)
    print(f"Loading road graph from {paths_dir}...")
    t0 = time.perf_counter()
    graph = RoadGraph.load_from_dir(paths_dir)
    print(f"Loaded {len(graph.nodes)} road nodes in {time.perf_counter() - t0:.2f}s.")
    print("Attaching read-only to gta_sa.exe (Ctrl+C to exit)...")

    reader = GtaMemoryReader()
    try:
        while True:
            st = reader.read_vehicle_state()
            wp = reader.read_map_waypoint()
            pid = reader.pid
            if pid is None:
                print("\r[PROBE] Waiting for gta_sa.exe...                    ", end="", flush=True)
            elif not st.in_vehicle:
                wp_str = f"WP=({wp.x:.1f},{wp.y:.1f})" if wp.active else "WP=none"
                print(
                    f"\r[PROBE] pid={pid} ON FOOT | {wp_str}                  ",
                    end="",
                    flush=True,
                )
            else:
                nk = graph.nearest_node(st.x, st.y, z=st.z)
                n = graph.nodes[nk]
                ndist = math.hypot(n.x - st.x, n.y - st.y)
                wp_str = f"WP=({wp.x:.1f},{wp.y:.1f})" if wp.active else "WP=none"
                vtype = "HELI" if st.is_heli else ("PLANE" if st.is_plane else ("BIKE" if st.is_bike else "CAR"))
                att_str = (
                    f" p={math.degrees(st.pitch_rad):+.0f} r={math.degrees(st.roll_rad):+.0f}"
                    if st.is_aircraft
                    else ""
                )
                print(
                    f"\r[PROBE] pid={pid} {vtype} pos=({st.x:.1f},{st.y:.1f},{st.z:.1f}) "
                    f"hdg={math.degrees(st.heading):+.0f}deg{att_str} spd={st.speed_kmh:.1f}km/h "
                    f"node={nk}({ndist:.1f}m) {wp_str}   ",
                    end="",
                    flush=True,
                )
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nProbe stopped.")
        return 0
    finally:
        reader.detach()


def run_simulate(cfg: AutopilotConfig, target: Optional[Tuple[float, float]]) -> int:
    """Run closed-loop simulator on a real San Andreas route and save telemetry CSV."""
    graph = RoadGraph.load_from_dir(cfg.paths_dir)
    start_key = graph.nearest_node(2490.0, -1668.0, z=13.0)
    gx, gy = target if target is not None else (1480.0, -1740.0)
    goal_key = graph.nearest_node(gx, gy, z=None)
    keys = graph.astar_route(
        start_key,
        goal_key,
        avoid_freeways=cfg.avoid_freeways,
        freeway_penalty=cfg.freeway_penalty,
    )
    if len(keys) < 2:
        print("Error: no drivable route found between start and goal.", file=sys.stderr)
        return 1

    poly, _lanes = graph.shifted_route_from_nodes(
        keys,
        lane_mode=cfg.lane_mode,
        right_lane_offset_m=cfg.right_lane_offset_m,
        oneway_multilane_offset_m=cfg.oneway_multilane_offset_m,
        smooth_corners=True,
    )
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / f"sim_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    res = run_closed_loop_sim(poly, cfg, max_sim_s=180.0, csv_out=csv_path)
    print("=== Closed-Loop Simulation Result ===")
    print(f"Route nodes     : {len(poly)} ({poly[0][:2]} -> {poly[-1][:2]})")
    print(f"Arrived         : {res.arrived} (remaining {res.remaining_m:.1f} m)")
    print(f"Sim time        : {res.sim_time_s:.1f} s ({res.steps} ticks @ {cfg.loop_hz} Hz)")
    print(f"RMS CTE         : {res.rms_cte_m:.3f} m")
    print(f"P95 CTE         : {res.p95_cte_m:.3f} m")
    print(f"Max CTE         : {res.max_cte_m:.3f} m")
    print(f"Steer flip rate : {res.steer_flip_hz:.3f} Hz")
    print(f"Avg speed       : {res.avg_speed_kmh:.1f} km/h")
    print(f"Avg tick time   : {res.avg_tick_ms:.4f} ms")
    print(f"Telemetry CSV   : {csv_path}")
    return 0 if res.arrived else 1


def run_tune(cfg: AutopilotConfig, cfg_path: Path, target: str, apply_changes: bool) -> int:
    """Analyze a CSV telemetry file or run simulator coordinate-search tuning."""
    if target.lower() == "sim":
        graph = RoadGraph.load_from_dir(cfg.paths_dir)
        p1, _l1 = graph.shifted_route_from_nodes(
            graph.astar_route(
                graph.nearest_node(2490.0, -1668.0, z=13.0),
                graph.nearest_node(1480.0, -1740.0, z=13.0),
                avoid_freeways=cfg.avoid_freeways,
                freeway_penalty=cfg.freeway_penalty,
            ),
            lane_mode=cfg.lane_mode,
            right_lane_offset_m=cfg.right_lane_offset_m,
            oneway_multilane_offset_m=cfg.oneway_multilane_offset_m,
            smooth_corners=True,
        )
        p2, _l2 = graph.shifted_route_from_nodes(
            graph.astar_route(
                graph.nearest_node(1415.0, -780.0, z=85.0),
                graph.nearest_node(866.0, -772.0, z=85.0),
                avoid_freeways=cfg.avoid_freeways,
                freeway_penalty=cfg.freeway_penalty,
            ),
            lane_mode=cfg.lane_mode,
            right_lane_offset_m=cfg.right_lane_offset_m,
            oneway_multilane_offset_m=cfg.oneway_multilane_offset_m,
            smooth_corners=True,
        )
        best_cfg, base_score, best_score = tune_in_simulator([p1, p2], cfg, max_sim_s=140.0)
        print("=== Simulator Coordinate-Search Tuning ===")
        print(f"Baseline score : {base_score:.3f}")
        print(f"Tuned score    : {best_score:.3f}")
        old_d = cfg.to_dict()
        new_d = best_cfg.to_dict()
        diffs = {k: (old_d[k], new_d[k]) for k in old_d if old_d[k] != new_d[k]}
        if diffs:
            for k, (ov, nv) in diffs.items():
                print(f"  {k}: {ov} -> {nv}")
            if apply_changes:
                best_cfg.save(cfg_path)
                print(f"Saved updated config to {cfg_path}")
        else:
            print("  Current config is already optimal on benchmark routes.")
        return 0

    csv_path = Path(target)
    if not csv_path.exists():
        print(f"Error: file not found: {csv_path}", file=sys.stderr)
        return 1
    metrics = analyze_run(csv_path)
    advice = suggest_tuning(metrics, cfg)
    print(f"=== Telemetry Analysis: {csv_path} ===")
    print(f"Samples         : {metrics.total_samples} ({metrics.duration_s:.1f} s)")
    print(f"RMS CTE         : {metrics.rms_cte_m:.3f} m")
    print(f"P95 CTE         : {metrics.p95_cte_m:.3f} m")
    print(f"Max CTE         : {metrics.max_cte_m:.3f} m")
    print(f"Steer flip rate : {metrics.steer_flip_hz:.3f} Hz")
    print(f"Mean speed err  : {metrics.mean_speed_err_kmh:.2f} km/h")
    print(f"Composite score : {metrics.composite_score:.3f}")
    print("Recommendations:")
    for note in advice.notes:
        print(f"  - {note}")
    if advice.recommended_changes:
        for k, v in advice.recommended_changes.items():
            print(f"  {k} -> {v}")
        if apply_changes:
            data = cfg.to_dict()
            data.update(advice.recommended_changes)
            AutopilotConfig.from_dict(data).save(cfg_path)
            print(f"Saved updated config to {cfg_path}")
    return 0


def _profile_cfg(base_cfg: AutopilotConfig, is_bike: bool) -> AutopilotConfig:
    if not is_bike:
        return base_cfg
    return replace(
        base_cfg,
        cruise_speed_kmh=base_cfg.bike_cruise_speed_kmh,
        highway_cruise_speed_kmh=max(base_cfg.highway_cruise_speed_kmh, 260.0),
        min_corner_speed_kmh=base_cfg.bike_min_corner_speed_kmh,
        max_lat_accel_mps2=17.5,
        lookahead_min_m=4.8,
        lookahead_max_m=20.0,
        lookahead_speed_gain=0.28,
        k_heading=2.25,
        k_cte=1.55,
        k_yaw_damp=0.10,
        speed_steer_damp=0.015,
        right_lane_offset_m=base_cfg.bike_right_lane_offset_m,
        handbrake_drift_enabled=False,
        speed_hysteresis_low_kmh=1.5,
        speed_hysteresis_high_kmh=34.0,
        throttle_switch_cooldown_s=0.08,
        dodge_trigger_dist_m=22.0,
        dodge_trigger_ttc_s=1.20,
        dodge_lateral_offset_m=2.1,
        twoway_overtake_enabled=False,
        follow_min_gap_m=5.0,
        follow_time_headway_s=0.42,
        follow_emergency_gap_m=4.0,
        pwm_steer_period_ms=160.0,
        pwm_steer_min_pulse_ms=55.0,
        pwm_steer_deadzone=0.12,
        pwm_steer_full_hold=0.38,
    )


def run_simulate_drift(cfg: AutopilotConfig, target: Optional[Tuple[float, float]]) -> int:
    """Run closed-loop RWD drift physics simulator on a curvy San Andreas route."""
    graph = RoadGraph.load_from_dir(cfg.paths_dir)
    start_key = graph.nearest_node(1415.0, -780.0, z=85.0)
    gx, gy = target if target is not None else (866.0, -772.0)
    goal_key = graph.nearest_node(gx, gy, z=None)
    keys = graph.astar_route(
        start_key,
        goal_key,
        avoid_freeways=cfg.avoid_freeways,
        freeway_penalty=cfg.freeway_penalty,
    )
    if len(keys) < 2:
        print("Error: no drivable route found for drift simulation.", file=sys.stderr)
        return 1

    poly, _lanes = graph.shifted_route_from_nodes(
        keys,
        lane_mode=cfg.lane_mode,
        right_lane_offset_m=cfg.right_lane_offset_m,
        oneway_multilane_offset_m=cfg.oneway_multilane_offset_m,
        smooth_corners=True,
    )
    res = run_drift_sim(poly, cfg, max_sim_s=95.0)
    print("=== Closed-Loop Drift Simulation Result ===")
    print(f"Route nodes       : {len(poly)} ({poly[0][:2]} -> {poly[-1][:2]})")
    print(f"Arrived           : {res.arrived} (remaining {res.remaining_m:.1f} m)")
    print(f"Sim time          : {res.sim_time_s:.1f} s ({res.steps} ticks @ {cfg.loop_hz} Hz)")
    print(f"Drift events      : {res.drift_events} (sustained {res.sustained_drift_s:.1f} s)")
    print(f"Max slip angle    : {res.max_slip_deg:.1f} deg")
    print(f"Countersteer ticks: {res.countersteer_ticks}")
    print(f"Spinouts          : {res.spinouts}")
    print(f"RMS / Max CTE     : {res.rms_cte_m:.2f} m / {res.max_cte_m:.2f} m")
    print(f"Avg speed         : {res.avg_speed_kmh:.1f} km/h")
    return 0 if (res.arrived and res.spinouts == 0) else 1


def _vehicle_kind(state: VehicleState) -> str:
    if state.is_heli:
        return "HELI"
    if state.is_plane:
        return "PLANE"
    if state.is_bike:
        return "BIKE"
    return "CAR"


def _render_hud(
    *,
    status: str,
    route_mode: str,
    lane_mode: str,
    veh_kind: str,
    recording: bool,
    state: VehicleState,
    track: Optional[TrackMetrics],
    lead: LeadVehicleInfo,
    cmd: ControlCommand,
    flight_cmd: Optional[FlightCommand],
    drift_enabled: bool,
    drift_telem: Optional[DriftTelemetry],
    keys: KeyState,
    tick_ms: float,
) -> None:
    w_box = "W" if keys.key_w else "."
    a_box = "A" if keys.key_a else "."
    s_box = "S" if keys.key_s else "."
    d_box = "D" if keys.key_d else "."
    rec_tag = "REC" if recording else "---"

    if veh_kind in ("HELI", "PLANE"):
        q_box = "Q" if keys.key_q else "."
        e_box = "E" if keys.key_e else "."
        u_box = "^" if keys.key_up else "."
        dn_box = "v" if keys.key_down else "."
        g_box = "G" if keys.key_gear else "."
        f_mode = flight_cmd.mode if flight_cmd else "IDLE"
        tgt_kmh = flight_cmd.target_kmh if flight_cmd else 0.0
        tgt_alt = flight_cmd.target_alt_m if flight_cmd else 0.0
        rem_s = f"{flight_cmd.remaining_m:6.0f}m" if flight_cmd else "   n/a "
        strip_s = f" [{flight_cmd.strip_name}]" if (flight_cmd and flight_cmd.strip_name) else ""
        warn_s = f" !!{flight_cmd.zone_warning}" if (flight_cmd and flight_cmd.zone_warning) else ""
        line = (
            f"\r[{status:<7}][{veh_kind:<5}][{f_mode:<11}][{rec_tag}] "
            f"spd={state.speed_kmh:5.1f}/{tgt_kmh:3.0f} alt={state.z:5.1f}/{tgt_alt:3.0f}m "
            f"p={math.degrees(state.pitch_rad):+4.0f} r={math.degrees(state.roll_rad):+4.0f} "
            f"rem={rem_s} [{w_box}{s_box}{a_box}{d_box}{q_box}{e_box}{u_box}{dn_box}{g_box}] "
            f"{tick_ms:.2f}ms{strip_s}{warn_s}   "
        )
        print(line, end="", flush=True)
        return

    b_box = "^" if (veh_kind == "BIKE" and keys.key_up) else ("B" if keys.key_space else ".")
    lane_tag = "R" if lane_mode == "right" else "C"
    veh_tag = "BIKE" if veh_kind == "BIKE" else "CAR "
    cte_s = f"{track.cte_m:+5.2f}m" if track else "  n/a "
    rem_s = f"{track.remaining_m:6.1f}m" if track else "   n/a "
    car_s = f"{lead.distance_m:4.0f}m@{lead.speed_kmh:3.0f}" if lead.detected else "   ---   "
    if drift_enabled and veh_kind == "CAR":
        d_phase = drift_telem.phase if drift_telem else "ARMED"
        d_slip = drift_telem.slip_deg if drift_telem else 0.0
        d_drv = drift_telem.drive_type if drift_telem else "R"
        drift_tag = f"[DRFT:{d_phase[:5]:<5} {d_slip:+4.0f}d {d_drv}]"
    else:
        drift_tag = ""
    line = (
        f"\r[{status:<7}][{veh_tag}][{route_mode:<6}/{lane_tag}]{drift_tag}[{rec_tag}] "
        f"spd={state.speed_kmh:5.1f}/{cmd.target_kmh:3.0f}km/h "
        f"cte={cte_s} rem={rem_s} car={car_s} "
        f"u=({cmd.u_steer:+.2f},{cmd.u_throttle:+.2f}) "
        f"[{w_box}{a_box}{s_box}{d_box}{b_box}] {tick_ms:.2f}ms   "
    )
    print(line, end="", flush=True)


def run_live(
    cfg: AutopilotConfig,
    dry_run: bool,
    target: Optional[Tuple[float, float]],
    exit_with_game: bool = False,
    drift_start: bool = False,
) -> int:
    """Run live autopilot loop (10 Hz ultra-light PAUSED, 60 Hz active PWM)."""
    paths_dir = resolve_paths_dir(cfg.paths_dir)
    print(f"Loading San Andreas road network from {paths_dir}...")
    graph = RoadGraph.load_from_dir(paths_dir)
    terrain_grid = TerrainGrid.from_road_graph(graph)
    print(
        f"Loaded {len(graph.nodes)} nodes (lane={cfg.lane_mode}, "
        f"cruise={cfg.cruise_speed_kmh:.0f}km/h, acc={cfg.traffic_avoidance}, air=HELI/PLANE). Starting PAUSED."
    )
    print(
        "Controls: [F5] Autopilot | [F6] Auto-Land (Air) | [ESC] Pause | [F7] Reroute | [F8] Record | [F9] Drift | [Ctrl+C] Quit"
    )

    reader = GtaMemoryReader()
    kb: KeyboardDriver = DummyKeyboard(focused=True) if dry_run else create_live_keyboard()
    atexit.register(kb.release_all)

    led_overlay: Optional[_StatusLedOverlay] = None
    if not dry_run and sys.platform != "win32" and hasattr(kb, "_display"):
        try:
            led_overlay = _StatusLedOverlay(kb._display)
        except Exception:
            led_overlay = None

    stop_requested = False

    def _on_sig(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)

    active_cfg = cfg
    active_veh_kind = "CAR"
    ctrl = CenterlineController(active_cfg)
    pwm = KeyboardPulseModulator(active_cfg)
    drift_ctrl = DriftController(active_cfg)
    drift_pwm = KeyboardPulseModulator(
        replace(
            active_cfg,
            pwm_steer_period_ms=active_cfg.drift_pwm_steer_period_ms,
            pwm_steer_min_pulse_ms=active_cfg.drift_pwm_steer_min_pulse_ms,
            pwm_steer_deadzone=0.08,
            pwm_steer_full_hold=0.55,
        )
    )
    flight_ctrl = FlightAutopilot(cfg, terrain_grid, road_graph=graph)
    flight_pwm = FlightPulseModulator(cfg)

    engaged = False
    drift_enabled = cfg.drift_mode_default or drift_start
    logger: Optional[TelemetryLogger] = None
    tracker: Optional[RouteTracker] = None
    route_mode = "NONE"
    last_wp: Optional[Tuple[float, float]] = None

    dt_tick = 1.0 / cfg.loop_hz
    dt_paused = 1.0 / cfg.paused_poll_hz
    ctrl_period_ticks = max(1, cfg.loop_hz // 30)
    hud_period_ticks = max(1, cfg.loop_hz // 10)
    paused_hud_period = max(1, cfg.paused_poll_hz // 2)

    last_state = VehicleState(in_vehicle=False)
    last_track: Optional[TrackMetrics] = None
    last_lead = LeadVehicleInfo(detected=False)
    last_cmd = ControlCommand(0.0, 0.0, cfg.cruise_speed_kmh, False)
    last_flight_cmd: Optional[FlightCommand] = None
    last_drift_telem: Optional[DriftTelemetry] = None
    last_keys = KeyState()

    seen_game = find_gta_sa_pid() is not None
    game_missing_since: Optional[float] = None

    tick = 0
    paused_ticks = 0
    try:
        while not stop_requested:
            t_start = time.monotonic()

            hotkeys = kb.poll_hotkeys()
            if "F5" in hotkeys:
                engaged = not engaged
                if not engaged:
                    kb.release_all()
                    ctrl.reset()
                    pwm.reset()
                    drift_ctrl.reset()
                    drift_pwm.reset()
                    flight_ctrl.reset()
                    flight_pwm.reset()
                    last_keys = KeyState()
                    last_lead = LeadVehicleInfo(detected=False)
                    last_flight_cmd = None
                    last_drift_telem = None
            if "Escape" in hotkeys and engaged:
                engaged = False
                kb.release_all()
                ctrl.reset()
                pwm.reset()
                drift_ctrl.reset()
                drift_pwm.reset()
                flight_ctrl.reset()
                flight_pwm.reset()
                last_keys = KeyState()
                last_lead = LeadVehicleInfo(detected=False)
                last_flight_cmd = None
                last_drift_telem = None
            if "F9" in hotkeys:
                drift_enabled = not drift_enabled
                drift_ctrl.reset()
                drift_pwm.reset()
                last_drift_telem = None
            if "F7" in hotkeys:
                tracker = None
                drift_ctrl.reset()
                flight_ctrl.reset()
            if "F6" in hotkeys and engaged and last_state.in_vehicle and last_state.is_aircraft:
                f6_goal = target
                if f6_goal is None:
                    wp_now = reader.read_map_waypoint()
                    f6_goal = (wp_now.x, wp_now.y) if wp_now.active else last_wp
                flight_ctrl.toggle_landing(last_state, f6_goal)

            if led_overlay is not None and (
                not engaged or (tick % ctrl_period_ticks == 0) or bool(hotkeys)
            ):
                is_paused_top = (not engaged and paused_ticks % cfg.paused_poll_hz == 0)
                is_active_top = (engaged and tick % cfg.loop_hz == 0)
                led_overlay.update(
                    engaged,
                    drift_enabled,
                    F8_REC_FLAG.exists(),
                    visible=kb.is_gta_focused(),
                    keep_top=(is_paused_top or is_active_top),
                )

            # Ultra-low-CPU idle wait when PAUSED (no memory reads, 10 Hz hotkey poll only)
            if not engaged:
                if exit_with_game and (paused_ticks % cfg.paused_poll_hz == 0):
                    pid_now = find_gta_sa_pid()
                    if pid_now is not None:
                        seen_game = True
                        game_missing_since = None
                    elif seen_game:
                        if game_missing_since is None:
                            game_missing_since = t_start
                        elif t_start - game_missing_since >= 2.0:
                            break
                work_ms = (time.monotonic() - t_start) * 1000.0
                if paused_ticks % paused_hud_period == 0:
                    _render_hud(
                        status="PAUSED",
                        route_mode=route_mode,
                        lane_mode=active_cfg.lane_mode,
                        veh_kind=active_veh_kind,
                        recording=(logger is not None),
                        state=VehicleState(in_vehicle=False),
                        track=None,
                        lead=LeadVehicleInfo(detected=False),
                        cmd=ControlCommand(0.0, 0.0, 0.0, False),
                        flight_cmd=None,
                        drift_enabled=drift_enabled,
                        drift_telem=None,
                        keys=KeyState(),
                        tick_ms=work_ms,
                    )
                paused_ticks += 1
                sleep_s = dt_paused - (time.monotonic() - t_start)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
                continue

            if tick % ctrl_period_ticks == 0:
                last_state = reader.read_vehicle_state()
                if last_state.in_vehicle:
                    new_kind = _vehicle_kind(last_state)
                    if new_kind != active_veh_kind:
                        active_veh_kind = new_kind
                        kb.release_all()
                        ctrl.reset()
                        pwm.reset()
                        drift_ctrl.reset()
                        drift_pwm.reset()
                        flight_ctrl.reset()
                        flight_pwm.reset()
                        tracker = None
                        last_track = None
                        last_lead = LeadVehicleInfo(detected=False)
                        last_flight_cmd = None
                        last_drift_telem = None
                        last_keys = KeyState()
                        if not last_state.is_aircraft:
                            active_cfg = _profile_cfg(cfg, last_state.is_bike)
                            ctrl.cfg = active_cfg
                            pwm = KeyboardPulseModulator(active_cfg)
                if reader.pid is not None:
                    seen_game = True
                    game_missing_since = None
                elif exit_with_game and seen_game:
                    if game_missing_since is None:
                        game_missing_since = t_start
                    elif t_start - game_missing_since >= 2.0:
                        break

                wp: MapWaypoint = reader.read_map_waypoint()
                focused = True if dry_run else (kb.is_gta_focused() if cfg.require_game_focus else True)
                can_drive = last_state.in_vehicle and focused

                if not can_drive:
                    kb.release_all()
                    ctrl.reset()
                    pwm.reset()
                    drift_ctrl.reset()
                    drift_pwm.reset()
                    flight_ctrl.reset()
                    flight_pwm.reset()
                    last_keys = KeyState()
                    last_lead = LeadVehicleInfo(detected=False)
                    last_cmd = ControlCommand(0.0, 0.0, 0.0, False)
                    last_flight_cmd = None
                    last_drift_telem = None
                    status = "UNFOCUSED" if not focused else "ON FOOT"
                elif last_state.is_aircraft:
                    active_goal: Optional[Tuple[float, float]] = target
                    if active_goal is None and wp.active:
                        active_goal = (wp.x, wp.y)
                    tracker = None
                    last_track = None
                    last_lead = LeadVehicleInfo(detected=False)
                    last_flight_cmd = flight_ctrl.compute(
                        last_state,
                        active_goal,
                        dt_tick * ctrl_period_ticks,
                    )
                    if last_flight_cmd.landed:
                        engaged = False
                        kb.release_all()
                        flight_ctrl.reset()
                        flight_pwm.reset()
                        last_keys = KeyState()
                        status = "LANDED"
                    else:
                        status = "DRY-RUN" if dry_run else "AUTO"
                else:
                    last_flight_cmd = None
                    active_goal = target
                    if active_goal is None and wp.active:
                        active_goal = (wp.x, wp.y)

                    wp_changed = (
                        active_goal is not None
                        and (
                            last_wp is None
                            or math.hypot(active_goal[0] - last_wp[0], active_goal[1] - last_wp[1]) > 8.0
                        )
                    )
                    if active_goal is None and last_wp is not None and route_mode == "WAYPOINT":
                        tracker = None
                        last_wp = None

                    if tracker is None or wp_changed:
                        tracker, route_mode = _build_route_tracker(graph, last_state, active_goal, active_cfg)
                        if active_goal is not None and wp.active and target is None:
                            route_mode = "WAYPOINT"
                        last_wp = active_goal

                    if tracker is not None:
                        last_track = tracker.update(last_state, active_cfg)
                        if last_track.arrived:
                            if route_mode == "CRUISE":
                                tracker, route_mode = _build_route_tracker(graph, last_state, None, active_cfg)
                                if tracker is not None:
                                    last_track = tracker.update(last_state, active_cfg)
                            else:
                                engaged = False
                                kb.release_all()
                                ctrl.reset()
                                pwm.reset()
                                last_keys = KeyState()
                                last_lead = LeadVehicleInfo(detected=False)
                                last_cmd = ControlCommand(0.0, 0.0, 0.0, False)
                                status = "ARRIVED"
                                continue

                        if last_track.off_route:
                            tracker, route_mode = _build_route_tracker(graph, last_state, active_goal, active_cfg)
                            if active_goal is not None and wp.active and target is None:
                                route_mode = "WAYPOINT"
                            if tracker is not None:
                                last_track = tracker.update(last_state, active_cfg)

                        if active_cfg.traffic_avoidance and last_track is not None:
                            npcs = reader.read_nearby_vehicles(last_state)
                            wanted_level = reader.read_wanted_level()
                            cops = reader.read_nearby_cops(last_state) if wanted_level > 0 else None
                            last_lead = detect_lead_vehicle(
                                last_state,
                                npcs,
                                tracker,
                                s_car=last_track.progress_m,
                                approaching_intersection=(last_track.curvature > 0.035),
                                wanted_level=wanted_level,
                                cops=cops,
                            )
                        else:
                            last_lead = LeadVehicleInfo(detected=False)

                        if drift_enabled and not last_state.is_bike:
                            last_cmd, last_drift_telem = drift_ctrl.compute(
                                last_state,
                                last_track,
                                tracker,
                                dt_tick * ctrl_period_ticks,
                                slow_for_arrival=(route_mode != "CRUISE"),
                                lead=last_lead,
                            )
                        else:
                            last_drift_telem = None
                            last_cmd = ctrl.compute(
                                last_state,
                                last_track,
                                dt_tick * ctrl_period_ticks,
                                slow_for_arrival=(route_mode != "CRUISE"),
                                lead=last_lead,
                            )
                        status = "REV" if last_cmd.reversing else ("DRY-RUN" if dry_run else "AUTO")
                    else:
                        status = "NO-PATH"
                        last_cmd = ControlCommand(0.0, 0.0, 0.0, False)
            else:
                focused = True if dry_run else (kb.is_gta_focused() if cfg.require_game_focus else True)
                has_guidance = (last_flight_cmd is not None) if last_state.is_aircraft else (tracker is not None)
                can_drive = last_state.in_vehicle and focused and has_guidance
                status = "DRY-RUN" if dry_run else ("AUTO" if can_drive else "HOLD")

            if (
                last_state.in_vehicle
                and last_state.is_aircraft
                and last_flight_cmd is not None
                and status in ("AUTO", "DRY-RUN")
            ):
                last_keys = flight_pwm.step(
                    last_flight_cmd.u_throttle,
                    last_flight_cmd.u_pitch,
                    last_flight_cmd.u_roll,
                    last_flight_cmd.u_yaw,
                    t_start,
                    gear_toggle=last_flight_cmd.gear_toggle,
                )
                kb.apply(last_keys)
            elif last_state.in_vehicle and (not last_state.is_aircraft) and tracker is not None and status in ("AUTO", "DRY-RUN", "REV"):
                active_car_pwm = (
                    drift_pwm
                    if (
                        drift_enabled
                        and not last_state.is_bike
                        and last_drift_telem is not None
                        and last_drift_telem.phase in (PHASE_INITIATE, PHASE_SUSTAIN)
                    )
                    else pwm
                )
                bike_tuck = bool(
                    last_state.is_bike
                    and last_cmd.u_throttle > 0.5
                    and abs(last_cmd.u_steer) < 0.35
                    and last_state.speed_kmh > 25.0
                    and not last_cmd.reversing
                    and ((t_start % 0.22) < 0.12)
                )
                last_keys = active_car_pwm.step(
                    last_cmd.u_steer,
                    last_cmd.u_throttle,
                    t_start,
                    handbrake=last_cmd.handbrake,
                    lean_forward=bike_tuck,
                )
                kb.apply(last_keys)
            else:
                kb.release_all()
                last_keys = KeyState()

            if logger is not None and last_state.in_vehicle and last_track is not None and (tick % ctrl_period_ticks == 0):
                logger.log_row(
                    timestamp=t_start,
                    x=last_state.x,
                    y=last_state.y,
                    z=last_state.z,
                    heading=last_state.heading,
                    speed_kmh=last_state.speed_kmh,
                    target_kmh=last_cmd.target_kmh,
                    yaw_rate=last_state.yaw_rate,
                    cte_m=last_track.cte_m,
                    alpha_rad=last_track.alpha_rad,
                    curvature=last_track.curvature,
                    u_steer=last_cmd.u_steer,
                    u_throttle=last_cmd.u_throttle,
                    key_a=last_keys.key_a,
                    key_d=last_keys.key_d,
                    key_w=last_keys.key_w,
                    key_s=last_keys.key_s,
                    game_steer_angle=last_state.steer_angle,
                )

            work_ms = (time.monotonic() - t_start) * 1000.0
            if tick % hud_period_ticks == 0:
                _render_hud(
                    status=status,
                    route_mode=route_mode,
                    lane_mode=active_cfg.lane_mode,
                    veh_kind=active_veh_kind,
                    recording=(logger is not None),
                    state=last_state,
                    track=last_track,
                    lead=last_lead,
                    cmd=last_cmd,
                    flight_cmd=last_flight_cmd,
                    drift_enabled=drift_enabled,
                    drift_telem=last_drift_telem,
                    keys=last_keys,
                    tick_ms=work_ms,
                )

            tick += 1
            sleep_s = dt_tick - (time.monotonic() - t_start)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    finally:
        if led_overlay is not None:
            led_overlay.close()
        kb.release_all()
        kb.close()
        reader.detach()
        if logger is not None:
            logger.close()
        print("\nAutopilot exited safely (all keys released).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gta-autopilot",
        description="GTA San Andreas centerline autopilot with PWM W/A/S/D control.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.json"),
        help="Path to JSON configuration file (default: config.json)",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Read-only live memory & road-graph diagnostic mode (no keyboard input)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full live controller without injecting keyboard events",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run closed-loop bicycle simulator on a real San Andreas route",
    )
    parser.add_argument(
        "--simulate-drift",
        action="store_true",
        help="Run closed-loop RWD drift physics simulator on a curvy San Andreas route",
    )
    parser.add_argument(
        "--drift",
        action="store_true",
        help="Start live autopilot with F9 Drift Mode armed",
    )
    parser.add_argument(
        "--tune",
        type=str,
        default=None,
        metavar="CSV_OR_SIM",
        help="Analyze a CSV log or pass 'sim' to run simulator parameter optimization",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write tuned parameters back to --config when using --tune",
    )
    parser.add_argument(
        "--target",
        type=parse_target_xy,
        default=None,
        metavar="X,Y",
        help="Manual X,Y world destination override (e.g. --target 1480,-1740)",
    )
    parser.add_argument(
        "--exit-with-game",
        action="store_true",
        help="Exit automatically once gta_sa.exe closes",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = AutopilotConfig.load(args.config) if args.config.exists() else AutopilotConfig()

    if args.probe:
        return run_probe(cfg)
    if args.simulate:
        return run_simulate(cfg, args.target)
    if args.simulate_drift:
        return run_simulate_drift(cfg, args.target)
    if args.tune is not None:
        return run_tune(cfg, args.config, args.tune, args.apply)
    return run_live(
        cfg,
        dry_run=args.dry_run,
        target=args.target,
        exit_with_game=args.exit_with_game,
        drift_start=args.drift,
    )


if __name__ == "__main__":
    raise SystemExit(main())

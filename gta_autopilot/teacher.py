"""Path-independent F8 human driving-style recorder and behavioral profiler."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import signal
import time
from typing import Any, Dict, List, Optional, Tuple

from Xlib import X, XK, display as xdisplay

try:
    from Xlib.ext import shape as xshape
except Exception:  # pragma: no cover - optional X11 SHAPE extension
    xshape = None

from gta_autopilot.config import AutopilotConfig
from gta_autopilot.memory import GtaMemoryReader, NpcVehicle, VehicleState
from gta_autopilot.road_graph import RoadGraph

TEACH_FIELDS = (
    "t",
    "x",
    "y",
    "z",
    "heading",
    "speed_kmh",
    "yaw_rate",
    "steer_angle",
    "gas_pedal",
    "brake_pedal",
    "k_w",
    "k_a",
    "k_s",
    "k_d",
    "k_space",
    "right_offset_m",
    "heading_err_rad",
    "fwd_lanes",
    "opp_lanes",
    "is_highway",
    "ahead_turn_deg",
    "front_dist_m",
    "front_lat_m",
    "front_spd_kmh",
    "front_same_dir",
    "near_dist_m",
    "near_lon_m",
    "near_lat_m",
    "near_spd_kmh",
    "health",
    "fwd_spd_kmh",
)


@dataclass(frozen=True, slots=True)
class RoadContext:
    right_offset_m: float = 0.0
    heading_err_rad: float = 0.0
    fwd_lanes: int = 1
    opp_lanes: int = 1
    is_highway: int = 0
    ahead_turn_deg: float = 0.0


@dataclass(frozen=True, slots=True)
class EntityContext:
    front_dist_m: float = 999.0
    front_lat_m: float = 0.0
    front_spd_kmh: float = 0.0
    front_same_dir: int = 0
    near_dist_m: float = 999.0
    near_lon_m: float = 0.0
    near_lat_m: float = 0.0
    near_spd_kmh: float = 0.0


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def nearest_road_context(graph: RoadGraph, state: VehicleState) -> RoadContext:
    """Estimate road alignment, lane offset, and upcoming curve without any active route."""
    if not state.in_vehicle or not graph.nodes:
        return RoadContext()

    cx = int(math.floor(state.x / graph.cell_size))
    cy = int(math.floor(state.y / graph.cell_size))

    f_norm = math.hypot(state.fx, state.fy)
    fx, fy = (state.fx / f_norm, state.fy / f_norm) if f_norm > 1e-6 else (
        math.cos(state.heading),
        math.sin(state.heading),
    )

    best_score = float("inf")
    best_ctx: Optional[RoadContext] = None

    for ix in range(cx - 1, cx + 2):
        for iy in range(cy - 1, cy + 2):
            for uk in graph._grid.get((ix, iy), ()):
                u = graph.nodes[uk]
                if abs(u.z - state.z) > 5.0:
                    continue
                for vk in graph.adj.get(uk, ()):
                    v = graph.nodes[vk]
                    dx, dy = v.x - u.x, v.y - u.y
                    seg_len = math.hypot(dx, dy)
                    if seg_len < 1.0:
                        continue
                    tx, ty = dx / seg_len, dy / seg_len
                    align = tx * fx + ty * fy
                    if align < 0.2:
                        continue
                    t = max(0.0, min(1.0, ((state.x - u.x) * dx + (state.y - u.y) * dy) / (seg_len * seg_len)))
                    px, py = u.x + t * dx, u.y + t * dy
                    dist = math.hypot(state.x - px, state.y - py)
                    meta = graph.get_edge_meta(uk, vk)
                    score = dist + (15.0 if meta.is_wrong_way else 0.0) + (1.0 - align) * 4.0
                    if score < best_score:
                        best_score = score
                        # Signed offset along right normal (ty, -tx)
                        right_off = (state.x - px) * ty + (state.y - py) * (-tx)
                        hdg_err = _wrap_angle(state.heading - math.atan2(ty, tx))
                        # Estimate sharpest turn immediately ahead from v
                        max_turn = 0.0
                        for wk in graph.adj.get(vk, ()):
                            if wk == uk:
                                continue
                            w = graph.nodes[wk]
                            wx, wy = w.x - v.x, w.y - v.y
                            wl = math.hypot(wx, wy)
                            if wl < 1.0:
                                continue
                            dot = max(-1.0, min(1.0, (tx * wx + ty * wy) / wl))
                            deg = math.degrees(math.acos(dot))
                            if deg > max_turn:
                                max_turn = deg
                        best_ctx = RoadContext(
                            right_offset_m=right_off,
                            heading_err_rad=hdg_err,
                            fwd_lanes=meta.fwd_lanes,
                            opp_lanes=meta.opp_lanes,
                            is_highway=1 if (u.is_highway or v.is_highway) else 0,
                            ahead_turn_deg=max_turn,
                        )
    return best_ctx if best_ctx is not None else RoadContext()


def nearest_entity_context(state: VehicleState, npcs: List[NpcVehicle]) -> EntityContext:
    """Compute closest ahead vehicle and closest overall vehicle in player frame (+lat=right)."""
    if not state.in_vehicle or not npcs:
        return EntityContext()

    f_norm = math.hypot(state.fx, state.fy)
    fx, fy = (state.fx / f_norm, state.fy / f_norm) if f_norm > 1e-6 else (
        math.cos(state.heading),
        math.sin(state.heading),
    )

    front_dist = 999.0
    front_lat = 0.0
    front_spd = 0.0
    front_same = 0

    near_dist = 999.0
    near_lon = 0.0
    near_lat = 0.0
    near_spd = 0.0

    for npc in npcs:
        if abs(npc.z - state.z) > 5.0:
            continue
        dx = npc.x - state.x
        dy = npc.y - state.y
        dist = math.hypot(dx, dy)
        lon = dx * fx + dy * fy
        # Right normal of (fx, fy) is (fy, -fx)
        lat = dx * fy + dy * (-fx)

        if dist < near_dist:
            near_dist = dist
            near_lon = lon
            near_lat = lat
            near_spd = npc.speed_kmh

        if 0.0 < lon < 60.0 and abs(lat) < 8.0 and lon < front_dist:
            front_dist = lon
            front_lat = lat
            front_spd = npc.speed_kmh
            front_same = 1 if (npc.fx * fx + npc.fy * fy) > 0.3 else 0

    return EntityContext(
        front_dist_m=front_dist,
        front_lat_m=front_lat,
        front_spd_kmh=front_spd,
        front_same_dir=front_same,
        near_dist_m=near_dist,
        near_lon_m=near_lon,
        near_lat_m=near_lat,
        near_spd_kmh=near_spd,
    )


def _pulse_durations_ms(times: List[float], flags: List[int]) -> List[float]:
    durs: List[float] = []
    start_t: Optional[float] = None
    for t, f in zip(times, flags):
        if f and start_t is None:
            start_t = t
        elif not f and start_t is not None:
            d = (t - start_t) * 1000.0
            if d >= 10.0:
                durs.append(d)
            start_t = None
    return durs


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[idx]


def analyze_driving_style(csv_path: str | Path) -> Dict[str, Any]:
    """Extract key rhythm, speed, lane-offset, and traffic-dodge habits from a teach CSV."""
    rows: List[Dict[str, float]] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({k: float(v) for k, v in r.items()})
    if not rows:
        raise ValueError(f"Empty teach CSV: {csv_path}")

    times = [r["t"] for r in rows]
    kw = [int(r["k_w"]) for r in rows]
    ka = [int(r["k_a"]) for r in rows]
    ks = [int(r["k_s"]) for r in rows]
    kd = [int(r["k_d"]) for r in rows]
    kad = [1 if (a or d) else 0 for a, d in zip(ka, kd)]

    w_pulses = _pulse_durations_ms(times, kw)
    ad_pulses = _pulse_durations_ms(times, kad)
    s_pulses = _pulse_durations_ms(times, ks)

    straight_spds = [r["speed_kmh"] for r in rows if r["ahead_turn_deg"] < 15.0 and r["speed_kmh"] > 5.0]
    curve_spds = [r["speed_kmh"] for r in rows if r["ahead_turn_deg"] >= 30.0 and r["speed_kmh"] > 5.0]
    twoway_offs = [
        r["right_offset_m"]
        for r in rows
        if r["opp_lanes"] >= 1 and r["fwd_lanes"] >= 1 and abs(r["heading_err_rad"]) < 0.35 and r["speed_kmh"] > 10.0
    ]
    oneway2_offs = [
        r["right_offset_m"]
        for r in rows
        if r["opp_lanes"] == 0 and r["fwd_lanes"] >= 2 and abs(r["heading_err_rad"]) < 0.35 and r["speed_kmh"] > 10.0
    ]

    near_front = [r for r in rows if r["front_dist_m"] < 28.0 and abs(r["front_lat_m"]) < 4.0 and r["speed_kmh"] > 15.0]
    brake_dists = [r["front_dist_m"] for r in near_front if r["k_s"] == 1 or r["brake_pedal"] > 0.1]
    dodge_left = sum(1 for r in near_front if r["k_a"] == 1 and r["k_s"] == 0)
    dodge_right = sum(1 for r in near_front if r["k_d"] == 1 and r["k_s"] == 0)
    rev_pulses = _pulse_durations_ms(times, [1 if (r["k_s"] == 1 and r["speed_kmh"] < 8.0) else 0 for r in rows])

    health_vals = [r["health"] for r in rows if "health" in r]
    health_lost = 0.0
    collision_events = 0
    if len(health_vals) >= 2:
        for i in range(1, len(health_vals)):
            drop = health_vals[i - 1] - health_vals[i]
            if drop > 1.5:
                health_lost += drop
                if i == 1 or (health_vals[i - 2] - health_vals[i - 1]) <= 1.5:
                    collision_events += 1

    stall_pulses = _pulse_durations_ms(
        times, [1 if (r["k_w"] == 1 and r["speed_kmh"] < 3.0) else 0 for r in rows]
    )
    stall_events = sum(1 for d in stall_pulses if d >= 1500.0)
    reverse_events = sum(1 for d in rev_pulses if d >= 300.0)

    duration_s = max(0.1, times[-1] - times[0])
    profile: Dict[str, Any] = {
        "samples": len(rows),
        "duration_s": round(duration_s, 1),
        "w_duty": round(sum(kw) / len(kw), 3),
        "w_pulse_p50_ms": round(_percentile(w_pulses, 0.5), 1),
        "steer_pulse_p50_ms": round(_percentile(ad_pulses, 0.5), 1),
        "steer_pulse_p85_ms": round(_percentile(ad_pulses, 0.85), 1),
        "brake_pulse_p50_ms": round(_percentile(s_pulses, 0.5), 1),
        "straight_speed_p50_kmh": round(_percentile(straight_spds, 0.5), 1),
        "straight_speed_p85_kmh": round(_percentile(straight_spds, 0.85), 1),
        "curve_speed_p50_kmh": round(_percentile(curve_spds, 0.5), 1),
        "twoway_right_offset_p50_m": round(_percentile(twoway_offs, 0.5), 2),
        "oneway2_right_offset_p50_m": round(_percentile(oneway2_offs, 0.5), 2),
        "entity_close_samples": len(near_front),
        "entity_brake_dist_p50_m": round(_percentile(brake_dists, 0.5), 2),
        "entity_dodge_left_count": dodge_left,
        "entity_dodge_right_count": dodge_right,
        "reverse_pulse_p50_ms": round(_percentile(rev_pulses, 0.5), 1),
        "health_lost": round(health_lost, 1),
        "collision_events": collision_events,
        "stall_events": stall_events,
        "reverse_events": reverse_events,
    }
    return profile


class _KeyLoggerX11:
    """Read-only X11 keymap poller (never grabs keys or injects input)."""

    def __init__(self) -> None:
        self._display = xdisplay.Display()
        self._codes: Dict[str, int] = {}
        for name, sym_name in (
            ("w", "w"),
            ("a", "a"),
            ("s", "s"),
            ("d", "d"),
            ("space", "space"),
            ("F8", "F8"),
        ):
            code = self._display.keysym_to_keycode(XK.string_to_keysym(sym_name))
            if code:
                self._codes[name] = code
        self._prev_f8 = False

    def poll(self) -> Tuple[Dict[str, int], bool]:
        keymap = self._display.query_keymap()
        state: Dict[str, int] = {}
        for name, code in self._codes.items():
            down = bool(keymap[code // 8] & (1 << (code % 8)))
            state[name] = 1 if down else 0
        f8_now = bool(state.get("F8", 0))
        f8_rising = f8_now and not self._prev_f8
        self._prev_f8 = f8_now
        return state, f8_rising

    def close(self) -> None:
        try:
            self._display.close()
        except Exception:
            pass


class _RecDotOverlay:
    """Tiny top-left red X11 dot shown only while F8 recording is active."""

    SIZE = 10

    def __init__(self, display: xdisplay.Display) -> None:
        self._display = display
        screen = display.screen()
        self._win = screen.root.create_window(
            8,
            8,
            self.SIZE,
            self.SIZE,
            0,
            screen.root_depth,
            X.InputOutput,
            X.CopyFromParent,
            background_pixel=0xFF1E1E,
            override_redirect=True,
        )
        self._visible = False
        if xshape is not None and display.has_extension("SHAPE"):
            pm = self._win.create_pixmap(self.SIZE, self.SIZE, 1)
            gc_clear = pm.create_gc(foreground=0, background=0)
            pm.fill_rectangle(gc_clear, 0, 0, self.SIZE, self.SIZE)
            gc_set = pm.create_gc(foreground=1, background=0)
            pm.fill_arc(gc_set, 0, 0, self.SIZE - 1, self.SIZE - 1, 0, 360 * 64)
            self._win.shape_mask(xshape.SO.Set, xshape.SK.Bounding, 0, 0, pm)
            self._win.shape_rectangles(xshape.SO.Set, xshape.SK.Input, X.Unsorted, 0, 0, [])
            gc_clear.free()
            gc_set.free()
            pm.free()

    def set_visible(self, visible: bool) -> None:
        if visible and not self._visible:
            self._win.map()
            self._win.configure(stack_mode=X.Above)
            self._display.flush()
            self._visible = True
        elif not visible and self._visible:
            self._win.unmap()
            self._display.flush()
            self._visible = False

    def keep_on_top(self) -> None:
        if self._visible:
            self._win.configure(stack_mode=X.Above)
            self._display.flush()

    def close(self) -> None:
        try:
            self.set_visible(False)
            self._win.destroy()
            self._display.flush()
        except Exception:
            pass


def run_recorder(cfg: AutopilotConfig) -> int:
    print(f"Loading road context graph from {cfg.paths_dir}...")
    graph = RoadGraph.load_from_dir(cfg.paths_dir)
    print(f"Teacher ready ({len(graph.nodes)} nodes). Press [F8] in GTA SA to START/STOP recording.")

    reader = GtaMemoryReader()
    kl = _KeyLoggerX11()
    dot: Optional[_RecDotOverlay] = None
    try:
        dot = _RecDotOverlay(kl._display)
    except Exception:
        dot = None
    stop_flag = False

    def _on_sig(_s, _f) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    recording = False
    fh = None
    writer = None
    csv_path: Optional[Path] = None
    sample_count = 0

    def _finish_recording() -> None:
        nonlocal recording, fh, writer, csv_path, sample_count
        if fh is not None:
            fh.flush()
            fh.close()
            fh = None
            writer = None
        if csv_path is not None and sample_count > 1:
            prof = analyze_driving_style(csv_path)
            json_path = csv_path.with_suffix(".json")
            json_path.write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
            print(f"\n[TEACH SAVED] {csv_path} ({sample_count} samples)")
            print(json.dumps(prof, indent=2))
        else:
            print("\n[TEACH STOPPED] Too few samples recorded.")
        recording = False
        csv_path = None
        sample_count = 0
        if dot is not None:
            dot.set_visible(False)

    try:
        while not stop_flag:
            t0 = time.monotonic()
            keys, f8_pressed = kl.poll()
            if f8_pressed:
                if not recording:
                    log_dir = Path(cfg.log_dir)
                    log_dir.mkdir(parents=True, exist_ok=True)
                    csv_path = log_dir / f"teach_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    fh = open(csv_path, "w", newline="", encoding="utf-8")
                    writer = csv.writer(fh)
                    writer.writerow(TEACH_FIELDS)
                    sample_count = 0
                    recording = True
                    if dot is not None:
                        dot.set_visible(True)
                    print(f"\n[TEACH REC STARTED] -> {csv_path}")
                else:
                    _finish_recording()

            if not recording:
                time.sleep(max(0.0, 0.1 - (time.monotonic() - t0)))
                continue

            st = reader.read_vehicle_state()
            if st.in_vehicle and writer is not None:
                npcs = reader.read_nearby_vehicles(st, max_dist_m=70.0)
                rc = nearest_road_context(graph, st)
                ec = nearest_entity_context(st, npcs)
                writer.writerow(
                    (
                        f"{t0:.4f}",
                        f"{st.x:.3f}",
                        f"{st.y:.3f}",
                        f"{st.z:.3f}",
                        f"{st.heading:.4f}",
                        f"{st.speed_kmh:.2f}",
                        f"{st.yaw_rate:.4f}",
                        f"{st.steer_angle:.4f}",
                        f"{st.gas_pedal:.3f}",
                        f"{st.brake_pedal:.3f}",
                        keys.get("w", 0),
                        keys.get("a", 0),
                        keys.get("s", 0),
                        keys.get("d", 0),
                        keys.get("space", 0),
                        f"{rc.right_offset_m:.3f}",
                        f"{rc.heading_err_rad:.4f}",
                        rc.fwd_lanes,
                        rc.opp_lanes,
                        rc.is_highway,
                        f"{rc.ahead_turn_deg:.1f}",
                        f"{ec.front_dist_m:.2f}",
                        f"{ec.front_lat_m:.2f}",
                        f"{ec.front_spd_kmh:.1f}",
                        ec.front_same_dir,
                        f"{ec.near_dist_m:.2f}",
                        f"{ec.near_lon_m:.2f}",
                        f"{ec.near_lat_m:.2f}",
                        f"{ec.near_spd_kmh:.1f}",
                        f"{st.health:.1f}",
                        f"{st.forward_speed_mps * 3.6:.2f}",
                    )
                )
                sample_count += 1
                if sample_count % 30 == 0 and fh is not None:
                    fh.flush()
                    if dot is not None:
                        dot.keep_on_top()
                    print(
                        f"\r[TEACH REC] n={sample_count} spd={st.speed_kmh:5.1f}km/h "
                        f"off={rc.right_offset_m:+.2f}m front={ec.front_dist_m:4.1f}m "
                        f"keys=W{keys.get('w',0)}A{keys.get('a',0)}S{keys.get('s',0)}D{keys.get('d',0)}  ",
                        end="",
                        flush=True,
                    )

            sleep_s = (1.0 / 30.0) - (time.monotonic() - t0)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    finally:
        if recording:
            _finish_recording()
        if dot is not None:
            dot.close()
        kl.close()
        reader.detach()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="gta-teach", description="F8 driving-style recorder & profiler.")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--analyze", type=Path, default=None, help="Analyze an existing teach CSV")
    args = parser.parse_args(argv)
    cfg = AutopilotConfig.load(args.config) if args.config.exists() else AutopilotConfig()

    if args.analyze is not None:
        prof = analyze_driving_style(args.analyze)
        print(json.dumps(prof, indent=2))
        return 0
    return run_recorder(cfg)


if __name__ == "__main__":
    raise SystemExit(main())

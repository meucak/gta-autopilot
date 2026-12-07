# GTA San Andreas Centerline Autopilot (`gta-autopilot`) — Design Specification

## 1. Scope (Phase 1 — Centerline / "Orta Şerit")
- **Goal:** Autonomous driving along the road centerline ("orta şerit") in GTA San Andreas (1.0 US) with zero computer-vision overhead on Toshi (i5-2430M / GeForce 315M), using discrete keyboard *bas-çek* (PWM) pulses on `W`, `A`, `S`, `D`.
- **Routing:**
  - Primary: Reads the in-game ESC map waypoint (`tRadarTrace` via `0xBA67F4`) and plans an A* route across the full San Andreas vehicle road network (`NODES0..63.DAT`, 27,083 main road nodes).
  - Fallback: When no map waypoint is placed, generates a forward free-cruise path along the straightest road continuation.
  - CLI Override: Supports `--target X,Y` for testing/point-to-point runs.
- **Explicitly Deferred to Phase 2:** Multi-lane right/left lane offset (`CNaviNode`), NPC traffic vehicle pool collision avoidance / car-following, and camera-based vision dataset collection/imitation learning.

## 2. Binary & Memory Architecture (GTA SA 1.0 US)
- **`NODES0.DAT`..`NODES63.DAT`:**
  - Header (`<5I`): `num_nodes`, `num_veh`, `num_ped`, `num_navi`, `num_links`.
  - `CPathNode` (`28` bytes, `<IIhhhHHHHBBI`): fixed-point `(x, y, z) = raw / 8.0`, `link_id`, `(area_id, node_id)`, `width / 16.0`, `flood_fill`, `flags` (`link_cnt = flags & 0xF`, water bit `1 << 7`).
  - Filtered to `flood_fill == 1` and `(flags & (1 << 7)) == 0`.
  - Links array at `20 + num_nodes*28 + num_navi*14` (`<HH` pairs of `target_area, target_node`).
- **Process Memory (1.0 US):**
  - `0xBA18FC`: `CVehicle*` player vehicle pointer (`0` when on foot).
  - `0xBA67F4`: `int32` target blip handle (`0` when inactive); index `handle >> 16` into `0xBA86F0` (`tRadarTrace`, stride `0x28`, position `3f` at `+0x08`, `blip_type` `uint8` at `+0x24`).
  - `CVehicle`: `+0x14` `CMatrix*` (`+0x10` forward vector `3f`, `+0x30` position `3f`), `+0x44` `m_vecMoveSpeed` (`* 50.0` m/s, `* 180.0` km/h), `+0x50` `m_vecTurnSpeed` (`wz`), `+0x494` `m_fSteerAngle`, `+0x49C` `m_fGasPedal`, `+0x4A0` `m_fBrakePedal`.
  - Read via Linux `process_vm_readv` (fallback `/proc/<pid>/mem`).

## 3. Control Law & PWM Keyboard ("Bas-Çek")
- **Loop Timing:** 60 Hz main tick (`16.67 ms`) for crisp PWM edge timing; memory read + controller update at 30 Hz (every 2nd tick) so CPU stays `<2%`.
- **Speed Control:** Combines 2D Menger curvature and segment turn-angle curvature $\kappa_{\max}$ over `[0..65 m]` ahead to set $v_{\text{curve}} = \sqrt{a_{\text{lat,max}} / \max(\kappa_{\max}, 10^{-4})}$, clamped to `[min_corner_speed_kmh, cruise_speed_kmh]`, with arrival ramp-down over the last `35 m`.
- **Steering Control Law (Pure Pursuit + Stanley CTE + Yaw Damping):**
  $$\delta_{\text{pp}} = \frac{\operatorname{atan2}(2 L \sin(\alpha),\ \max(L_d, 4.0))}{0.55}$$
  $$u_{\text{raw}} = k_{\text{heading}} \delta_{\text{pp}} - k_{\text{cte}} \operatorname{atan2}(\text{cte}, \max(v, 2.0)) - k_{\text{yaw}} \omega_z$$
  $$u_{\text{steer}} = \operatorname{clamp}\!\left(\frac{u_{\text{raw}}}{1 + k_v v},\ -1,\ +1\right)$$
  Sign convention: `alpha > 0` (target left of heading) and `cte < 0` (car right of centerline) produce `u_steer > 0` (`A` / left). Elevation projection uses a 4 m deadband (`max(0, |dz| - 4)`) so steep hills do not stall segment tracking while bridges remain separated.
- **PWM Modulator:** Maps `|u|` in `[deadzone, full_hold]` linearly to duty cycle `[min_pulse_ms / period_ms, 1.0]`. Never presses opposing keys simultaneously (`A` & `D`, `W` & `S`).
- **Safety Invariants:** Starts disengaged (`F1` toggles); disengages and releases all keys immediately on exit, focus loss (when `require_game_focus=true`), or leaving vehicle; stuck detector triggers brief reverse recovery.

## 4. Telemetry & Offline Tuning
- Press `F2` (or `--simulate`) to log CSV telemetry (`timestamp, x, y, z, heading, speed_kmh, target_kmh, yaw_rate, cte_m, alpha_rad, curvature, u_steer, u_throttle, key_a, key_d, key_w, key_s, game_steer_angle`).
- `tuner.py` scores runs on RMS cross-track error, max CTE, oscillation flip rate, and speed tracking, and can optimize gains inside the closed-loop bicycle simulator.

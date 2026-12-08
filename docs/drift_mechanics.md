# GTA San Andreas Drift Mechanics & Slip-Angle Control Research

## 1. GTA San Andreas `handling.cfg` Vehicle Physics

In GTA San Andreas (`data/handling.cfg`), drift behavior is governed by mass, rotational inertia, center-of-mass offset, drive layout, steering lock, and tire traction parameters:

| Model | Mass (kg) | TurnMass | Drive | TractionMult | TractionLoss | TractionBias | SteeringLock (°) | BrakeDecel |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| `ELEGY` | 1500 | 3500 | `R` (RWD) | 0.65 | 0.90 | 0.50 | 35.0 | 8.0 |
| `BANSHEE` | 1400 | 3000 | `R` (RWD) | 0.75 | 0.89 | 0.50 | 34.0 | 8.0 |
| `ZR350` | 1400 | 2980 | `R` (RWD) | 0.80 | 0.80 | 0.51 | 30.0 | 11.1 |
| `BUFFALO` | 1500 | 4000 | `R` (RWD) | 0.70 | 0.90 | 0.50 | 30.0 | 11.0 |
| `SULTAN` | 1400 | 3400 | `4` (AWD) | 0.80 | 0.80 | 0.50 | 30.0 | 10.0 |

Key takeaways from GTA SA's physics engine:
1. **Binary-ish Breakaway + Weight Transfer:** Unlike progressive pacejka tire sims, GTA SA breaks rear traction sharply when lateral G-force or handbrake (`Space`) exceeds `fTractionLoss`, shifting the rear axle into a low-lateral-grip slide state.
2. **Handbrake Kick (`Space`):** Locks/reduces rear lateral grip while applying longitudinal deceleration (`fHandBrakeDeceleration`), pitching weight onto the front tires so the rear swings out rapidly.
3. **No Built-in Countersteer Assist:** Keyboard `A`/`D` inputs ramp steering lock directly without automatic self-aligning torque. Sustaining a slide without spinning out requires high-frequency PWM countersteer pulses (`~110 ms` period, `~28 ms` min pulse) paired with RWD power-over throttle (`W`) feathering.

## 2. Body-Frame Slip Angle ($\beta$) Math

From the game's `CMatrix` forward vector $(f_x, f_y)$ and `m_vecMoveSpeed` scaled to $\text{m/s}$ $(v_x, v_y)$:

$$v_{\text{fwd}} = \frac{v_x f_x + v_y f_y}{\|(f_x, f_y)\|}, \qquad v_{\text{left}} = \frac{-v_x f_y + v_y f_x}{\|(f_x, f_y)\|}$$

$$\beta = \operatorname{atan2}(v_{\text{left}}, v_{\text{fwd}})$$

Sign convention:
- **Left turn / Left drift** (`turn_dir = +1`, nose points left of velocity vector): $v_{\text{left}} < 0 \implies \beta < 0$.
- **Right turn / Right drift** (`turn_dir = -1`, nose points right of velocity vector): $v_{\text{left}} > 0 \implies \beta > 0$.

## 3. Unified Slip-Angle & Countersteer Control Law

During the `SUSTAIN` phase, the controller tracks a curvature-dependent target slip angle $\beta_{\text{des}} = -\text{turn\_dir} \cdot \beta_{\text{mag}}$ and target yaw rate $r_{\text{des}}$:

$$u_{\text{steer}} = \operatorname{clamp}\!\Big(k_{\text{slip}}(\beta - \beta_{\text{des}}) - k_{\text{yaw}}(r - r_{\text{des}}) - k_{\text{cte}}\operatorname{atan2}(\text{cte}, \max(v, 4)),\ -1,\ +1\Big)$$

- If a left drift over-rotates ($\beta < \beta_{\text{des}}$ or $r > r_{\text{des}}$), $u_{\text{steer}} < 0$ commands **rightward countersteer (`D`)**.
- If slip angle decays toward zero ($\beta > \beta_{\text{des}}$), $u_{\text{steer}} > 0$ adds **leftward steering (`A`)** while `W` applies power-over throttle.
- **Spin-out guard:** If $|\beta| \ge \beta_{\text{spinout}}$ or $\text{turn\_dir}\cdot r > 2.25\ \text{rad/s}$, throttle cuts immediately (`u_throttle = 0`) and full opposite lock is applied (`u_steer = -turn_dir`).

## 4. 4-Phase Drift State Machine (`F9` Drift Mode)

1. **`ARMED` (Approach):** Drives via `CenterlineController` with elevated corner-entry lateral acceleration budget so the car enters curves above `drift_entry_min_kmh` (`46 km/h`).
2. **`INITIATE`:** Sharp turn-in (`u_steer = 0.95 * turn_dir`) + handbrake tap (`Space`) until $|\beta| \ge 0.18\ \text{rad}$ or yaw rate builds (`>= 1.10 rad/s`).
3. **`SUSTAIN`:** Releases handbrake, runs closed-loop slip-angle countersteer + power-over `W` modulation until the road straightens or traffic requires emergency braking.
4. **`EXIT`:** Smoothly unwinds slip and blends back to `CenterlineController` centerline tracking with a `0.60 s` cooldown before the next initiation.

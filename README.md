# GTA San Andreas Autonomous Driver (`gta-autopilot` v0.2.0)

Zero-computer-vision, low-CPU autonomous driving system for **GTA San Andreas (1.0 US)** on Linux (Proton/Wine), using the game's internal road & lane graph (`NODES*.DAT` + `CNaviNode`), live process telemetry, `CVehicle Pool` NPC traffic tracking (ACC), Pure Pursuit + Stanley steering, and PWM (*bas-çek*) `W/A/S/D` keyboard pulses.

## Features
- **Right-Lane Driving & One-Way Legal A\* Routing:** Parses `CPathNode`, `CNaviNode`, and `NaviLinks` across all 64 `NODES*.DAT` files (27,083 main road nodes) to shift paths into the right-hand lane (`2.6 m` on two-way roads, `1.8 m` on multi-lane one-ways) and penalize wrong-way edges.
- **In-Game Map Waypoint + Free Cruise:** Automatically routes to the ESC map waypoint (`tRadarTrace` at `0xBA6774`), or continues along the straightest legal road ahead when no waypoint is placed.
- **Vision-Free Live Telemetry & NPC Traffic ACC:** Reads player vehicle state and nearby NPC vehicles from `CPools::ms_pVehiclePool` (`0xB74494`) via `process_vm_readv` (`/proc/<pid>/mem` fallback) in `<1 ms`, maintaining safe following distance (`9 m + 1.1 s`) and emergency braking (`<= 7.5 m`).
- **Fast Cruise + Curvature Speed Control:** Cruises up to `105 km/h` with full-throttle acceleration and slows before sharp corners/intersections.
- **Low-CPU PAUSED Idle & Game Lifecycle:** Polls hotkeys at `10 Hz` (`~0%` memory/CPU load) while `PAUSED`, and supports `--exit-with-game` to exit automatically when `gta_sa.exe` closes.
- **PWM *Bas-Çek* Keyboard Driver (`XTestKeyboard`):** Sends X11 `W/A/S/D` key pulses only on state transitions, enforces opposing-key mutual exclusion, pauses when unfocused or on foot, and releases all keys safely on exit.
- **Closed-Loop Simulator & Telemetry Tuner:** Includes a 2D bicycle physics simulator, CSV telemetry logging, run quality analysis, and coordinate-search gain tuning.

## Requirements
- Linux with X11 (`XTEST` extension)
- Python 3.10+
- Python packages: `numpy`, `python-xlib`, `pytest` (for tests)
- GTA San Andreas 1.0 US (`NODES0.DAT`..`NODES63.DAT` path configured in `config.json`)

## Usage
### 1. Verify Memory Reading (Read-Only Probe)
Launch GTA San Andreas, enter a vehicle, and run:
```bash
./run.sh --probe
```

### 2. Live Autopilot
```bash
./run.sh
```
The autopilot starts in **PAUSED** mode:
- **`F4`**: Toggle autopilot ON / OFF
- **`F5`**: Start / stop CSV telemetry logging (`logs/`)
- **`F6`**: Force route recalculation
- **`Ctrl+C`**: Exit safely (releases all keys)

Optional flags:
- `--dry-run`: Run live memory + routing + PWM logic without injecting keyboard events.
- `--target X,Y`: Drive to a specific world coordinate instead of the ESC map waypoint.
- `--exit-with-game`: Exit cleanly once `gta_sa.exe` closes.
- `--config PATH`: Use a custom JSON config file (default: `config.json`).

### 3. Closed-Loop Simulator & Parameter Tuning
```bash
./run.sh --simulate
./run.sh --tune sim
./run.sh --tune logs/sim_YYYYMMDD_HHMMSS.csv
```
Pass `--apply` with `--tune` to write recommended changes back to `config.json`.

## Configuration
All controller, curvature, PWM timing, and safety parameters live in `config.json` (validated by `gta_autopilot/config.py`).

## Tests
```bash
pytest -v
```

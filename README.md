# GTA San Andreas Centerline Autopilot (`gta-autopilot`)

Zero-computer-vision, low-CPU autonomous centerline driving system for **GTA San Andreas (1.0 US)** on Linux (Proton/Wine), using the game's internal road node graph (`NODES*.DAT`), live process telemetry, Pure Pursuit + Stanley steering control, and PWM (*bas-çek*) `W/A/S/D` keyboard pulses.

## Features
- **Full San Andreas Road Network & A\* Routing:** Parses all 64 `NODES*.DAT` files (27,083 main drivable road nodes) with a 2D spatial hash grid and turn-penalized A\* pathfinding.
- **In-Game Map Waypoint + Free Cruise:** Automatically routes to the ESC map waypoint (`tRadarTrace`), or continues along the straightest road ahead when no waypoint is placed.
- **Vision-Free Live Telemetry:** Reads player vehicle coordinates, heading, speed, yaw rate, and steering angle from `gta_sa.exe` via `process_vm_readv` (`/proc/<pid>/mem` fallback) with `<1%` CPU overhead.
- **Pure Pursuit + Curvature Speed Control:** Computes lookahead steering with Stanley cross-track correction and slows before sharp corners/intersections.
- **PWM *Bas-Çek* Keyboard Driver (`XTestKeyboard`):** Sends X11 `W/A/S/D` key pulses only on state transitions, enforces opposing-key mutual exclusion, pauses automatically when unfocused or on foot, and releases all keys safely on exit.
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
- **`F1`**: Toggle autopilot ON / OFF
- **`F2`**: Start / stop CSV telemetry logging (`logs/`)
- **`F3`**: Force route recalculation
- **`Ctrl+C`**: Exit safely (releases all keys)

Optional flags:
- `--dry-run`: Run live memory + routing + PWM logic without injecting keyboard events.
- `--target X,Y`: Drive to a specific world coordinate instead of the ESC map waypoint.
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

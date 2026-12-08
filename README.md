# GTA San Andreas Autonomous Driver & Pilot (`gta-autopilot` v0.7.0)

Zero-computer-vision, low-CPU autonomous driving system for **GTA San Andreas (1.0 US)** on Linux (Proton/Wine), using the game's internal road & lane graph (`NODES*.DAT` + `CNaviNode`), live process telemetry, `CVehicle Pool` NPC traffic tracking (ACC), Pure Pursuit + Stanley steering, and PWM (*bas-çek*) `W/A/S/D` + handbrake pulses.

## Features
- **Right-Lane `CNaviNode` + `NaviLinks` Legal A\* Routing:** Parses `CPathNode`, `CNaviNode`, and `NaviLinks` across all 64 `NODES*.DAT` files (27,083 main road nodes) with Bezier corner smoothing, freeway penalty, and heading-aware nearest-node selection to stay in the legal right-hand lane and penalize wrong-way edges.
- **In-Game Map Waypoint + Free Cruise:** Automatically routes to the ESC map waypoint (`tRadarTrace` at `0xBA6774`), or continues along the straightest legal road ahead when no waypoint is placed.
- **Vision-Free Live Telemetry & NPC Traffic ACC:** Reads player vehicle state and nearby NPC vehicles from `CPools::ms_pVehiclePool` (`0xB74494`) via `process_vm_readv` (`/proc/<pid>/mem` fallback) in `<1 ms`, maintaining safe following distance (`8.5 m + 1.15 s`), intersection cross-traffic yielding, and emergency braking.
- **Telemetry-Backed Bidirectional Overtaking:** Features TTC-scaled early trigger up to `52 m`, speed-scaled side-lane (`28–52 m`) and oncoming lookahead, left/right multi-lane passing, abeam hold safety (`left_abeam`/`right_abeam`), and a stale-hold ACC guard.
- **City / Highway Speed Profiles & Cornering Craft:** Drives at `128 km/h` city / `185 km/h` highway (`145 / 195 km/h` on bikes), using a `12 m` chord-smoothed curvature speed planner, real-time heading-angle speed cap, off-throttle corner lift-off, and car handbrake (`Space`) drift tap with `W` release.
- **Schmitt `W` Latch & Anti-Deadlock Guards:** Uses Schmitt `W` latching with coast-first deceleration, deadlock-free `W<->S` switch cooldown, No-Reverse Brake Guard, and zero stationary steering spam.
- **3D Helicopter & Airplane Autopilot (`flight.py`):** Automatically switches to 4-axis flight PWM (`W/S` throttle/collective, `Up/Down` pitch, `A/D` bank/roll, `Q/E` yaw) for helicopters (`HELI`) and airplanes (`PLANE`), avoiding **Area 69** and **Easter Basin Naval Station** restricted airspace, maintaining terrain & skyscraper/Mount Chiliad altitude clearance via `TerrainGrid` + `OBSTACLE_ZONES`, flying to the ESC waypoint (`HOVER` / `ORBIT` on arrival) or cruising the 12-point San Andreas scenic loop.
- **Driving Style Recorder (`teach.sh` / `F8`):** Includes a 30 Hz X11 + road/entity/health/speed telemetry recorder and analyzer (`logs/teach_*.csv`, `.json`).
- **Low-CPU `PAUSED` Idle & Game Lifecycle:** Polls hotkeys at `10 Hz` while `PAUSED`, and integrates with `gta-sa` via `--exit-with-game` to start automatically when GTA San Andreas launches and exit cleanly when `gta_sa.exe` closes.
- **PWM *Bas-Çek* Keyboard Driver (`XTestKeyboard`):** Sends X11 key pulses on state transitions, enforces opposing-key mutual exclusion, pauses when unfocused or on foot, and releases all keys safely on exit.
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
- **`F5`**: Toggle autopilot ON / OFF
- **`ESC`**: Immediately pause autopilot and release all keys
- **`F9`**: Toggle **Drift Mode** ON / OFF (slip-angle countersteer + handbrake initiation)
- **`F6`**: Start / stop CSV telemetry logging (`logs/`)
- **`F7`**: Force route recalculation
- **`Ctrl+C`**: Exit safely (releases all keys)

Optional flags:
- `--dry-run`: Run live memory + routing + PWM logic without injecting keyboard events.
- `--drift`: Start with F9 Drift Mode armed.
- `--simulate-drift`: Run closed-loop RWD drift simulator on a curvy San Andreas route.
- `--target X,Y`: Drive to a specific world coordinate instead of the ESC map waypoint.
- `--exit-with-game`: Exit cleanly once `gta_sa.exe` closes.
- `--config PATH`: Use a custom JSON config file (default: `config.json`).

### 3. Driving Style Recorder (`F8`)
Record live manual or autopilot driving alongside road, traffic, health, and key telemetry at 30 Hz:
```bash
./teach.sh
```
Press **`F8`** in-game to start/stop recording to `logs/teach_YYYYMMDD_HHMMSS.csv` + `.json`.

### 4. Closed-Loop Simulator & Parameter Tuning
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

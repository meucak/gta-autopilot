# GTA San Andreas Autonomous Driver & Pilot (`gta-autopilot` v0.8.0 `drift-mode`)

Zero-computer-vision, low-CPU autonomous driving and flight system for **GTA San Andreas (1.0 US)** on Linux (Proton/Wine), using the game's internal road & lane graph (`NODES*.DAT` + `CNaviNode`), live process telemetry, `CVehicle Pool` / `CPed Pool` tracking, Pure Pursuit + Stanley steering, and PWM (*bas-çek*) keyboard control.

## Features
- **Right-Lane `CNaviNode` + `NaviLinks` Legal A\* Routing:** Parses `CPathNode`, `CNaviNode`, and `NaviLinks` across all 64 `NODES*.DAT` files (27,083 main road nodes) with Bezier corner smoothing, freeway penalty, and heading-aware nearest-node selection to stay in the legal right-hand lane and penalize wrong-way edges.
- **In-Game Map Waypoint + Free Cruise:** Automatically routes to the ESC map waypoint (`tRadarTrace` at `0xBA6774`), or continues along the straightest legal road ahead when no waypoint is placed.
- **Vision-Free Live Telemetry, NPC ACC & Wanted Police Evasion:** Reads player vehicle state, NPC vehicles (`CPools::ms_pVehiclePool` at `0xB74494`), wanted level, and nearby cops (`CPed Pool`, scanned only when `wanted_level > 0`) via `process_vm_readv` in `<1 ms`; swerves around police barricades/shooters or triggers short reverse escapes when boxed in.
- **Fast Car & High-Speed Motorcycle (`BIKE`) Profiles:**
  - **Cars:** `158 km/h` city / `215 km/h` highway (`min_corner=46 km/h`), smooth `A/D` PWM steering (`230 / 92 ms`).
  - **Motorcycles (`BIKE`):** `240 km/h` city / `260 km/h` highway, GTA SA `Up`-arrow forward-lean tuck boost (`120 ms ON / 100 ms OFF`), no corner throttle lift-off, `60 km/h` 90° intersection braking with `110 m` curvature lookahead, tight lane-centering (`k_cte=1.55`, `lookahead_max=20 m`), and `0 km/h` traffic deadlock escape.
- **`F9` Drift Mode & Drivetrain Profiler (`drift.py`):** 4-phase slip-angle state machine with `vehicles.ide` + `handling.cfg` drivetrain detection (`RWD` / `FWD` / `AWD`) and `FWD` `W+Space` overlap.
- **Schmitt `W` Latch & Anti-Deadlock Guards:** Uses Schmitt `W` latching with coast-first deceleration, deadlock-free `W<->S` switch cooldown, No-Reverse Brake Guard, and zero stationary steering spam.
- **3D Helicopter & Airplane Autopilot with Auto Takeoff & Landing (`flight.py`):** Automatically switches to 4-axis flight PWM (`W/S` throttle/collective, `Up/Down` pitch, `A/D` bank/roll, `Q/E` yaw, `2` landing gear) for helicopters (`HELI`) and airplanes (`PLANE`), avoiding **Area 69** and **Easter Basin Naval Station** restricted airspace and `OBSTACLE_ZONES`:
  - **Helicopters:** Automatic vertical `TAKEOFF` climb-out (`+25 m`), waypoint `APPROACH -> ALIGN -> DESCENT -> FLARE -> LANDED` (with `0x960` `m_nNumContactWheels` ground-contact detection for both ground pads and rooftops), or manual `F6` instant auto-land.
  - **Airplanes:** Runway taxi alignment (`TAKEOFF:ALGN`) + straight `ROLL -> ROT -> CLMB` with single-shot gear retraction (`0x9CC`), automatic **per-airport Standard Approaches** (`LAND:STAR -> LAND:IAF -> LAND:FINAL -> LAND:FLARE -> LAND:ROLL`) triggered when an ESC waypoint lies inside any of the 4 verified `AirportZone` boundaries (**SF Easter Bay** over-water RWY 22, **LSIA** over-ocean RWY 09 clear of downtown skyscrapers & threshold blast wall, **LV Airport** North/South RWY 18/36, **Verdant Meadows** West→East RWY 09 canyon rock bypass), plus `GO_AROUND` protection and `F6` **parallel road landing strip synthesis** (`ROAD_STRIP` via `RoadGraph`).
- **Driving Style Recorder (`teach.sh` / `F8`):** 30 Hz X11 + road/entity/health/speed telemetry recorder and analyzer (`logs/teach_*.csv`, `.json`).
- **Focus-Only 3-LED Overlay & Low-CPU Idle:** Top-left 3-LED blue status bar (`[F5 Autopilot, F9 Drift, F8 Record]`) rendered via click-through X11 `SHAPE` window only while GTA SA is focused; polls hotkeys at `10 Hz` while `PAUSED` and supports `--exit-with-game`.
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
- **`F6`**: Toggle aircraft Auto-Land (`HELI` vertical land / `PLANE` runway or parallel road strip)
- **`ESC`**: Immediately pause autopilot and release all keys
- **`F7`**: Force route recalculation
- **`F8`**: Toggle 30 Hz driving telemetry recording (`teach.sh`)
- **`F9`**: Toggle **Drift Mode** ON / OFF (slip-angle countersteer + handbrake initiation)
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

# Antigravity — ADAS System Architecture

> **Version:** 1.0.0  
> **Date:** 2026-03-17  
> **Classification:** Internal — Engineering

---

## 1. Executive Summary

**Antigravity** is a modular, Python-based Advanced Driver Assistance System (ADAS) designed for rapid prototyping and validation inside the [CARLA Simulator](https://carla.org/). The architecture follows a **sense → plan → act** pipeline with real-time constraints, and is decomposed into five primary layers:

| Layer | Responsibility |
|---|---|
| **Simulation** | Sensor abstraction and CARLA bridge |
| **Perception** | Lane, sign, pedestrian, and vehicle detection |
| **Planning** | Behavioral decision-making and path planning |
| **Control** | Vehicle actuation via PID controllers |
| **Features** | Higher-level ADAS features (Autopilot, TJA) |

---

## 2. High-Level Architecture Diagram

```mermaid
graph TB
    subgraph CARLA["CARLA Simulator"]
        World["World / Map"]
        Sensors["Sensor Suite"]
        Vehicle["Ego Vehicle"]
    end

    subgraph Antigravity["Antigravity ADAS"]
        subgraph SimLayer["Simulation Layer"]
            Bridge["CARLA Bridge"]
            SensorMgr["Sensor Manager"]
        end

        subgraph Perception["Perception Layer"]
            LaneDet["Lane Detection"]
            SignRec["Traffic Sign Recognition"]
            PedDet["Pedestrian Detection"]
            VehDet["Vehicle Detection"]
        end

        subgraph Fusion["Sensor Fusion"]
            WorldModel["World Model"]
        end

        subgraph Planning["Planning Layer"]
            BehavPlanner["Behavioral Planner"]
            PathPlanner["Path Planner"]
        end

        subgraph Control["Control Layer"]
            LongCtrl["Longitudinal Controller"]
            LatCtrl["Lateral Controller"]
            VehicleCmd["Vehicle Command Interface"]
        end

        subgraph Features["Feature Layer"]
            Autopilot["Basic Autopilot"]
            TJA["Traffic Jam Assist"]
        end

        subgraph Core["Core Services"]
            EventBus["Event Bus"]
            Config["Config Manager"]
            Logger["Logging"]
            Telemetry["Telemetry / HUD"]
        end
    end

    Sensors -->|raw data| Bridge
    Bridge --> SensorMgr
    SensorMgr --> LaneDet
    SensorMgr --> SignRec
    SensorMgr --> PedDet
    SensorMgr --> VehDet

    LaneDet --> WorldModel
    SignRec --> WorldModel
    PedDet --> WorldModel
    VehDet --> WorldModel

    WorldModel --> BehavPlanner
    BehavPlanner --> PathPlanner

    PathPlanner --> LongCtrl
    PathPlanner --> LatCtrl

    LongCtrl --> VehicleCmd
    LatCtrl --> VehicleCmd
    VehicleCmd -->|throttle, steer, brake| Vehicle

    Features -.->|orchestrates| BehavPlanner
    Features -.->|reads| WorldModel

    Core -.->|provides services to all| SimLayer
    Core -.->|provides services to all| Perception
    Core -.->|provides services to all| Planning
    Core -.->|provides services to all| Control

    style CARLA fill:#1a1a2e,stroke:#e94560,color:#fff
    style Antigravity fill:#0f3460,stroke:#16213e,color:#fff
    style SimLayer fill:#162447,stroke:#1b1b2f,color:#e0e0e0
    style Perception fill:#1a1a2e,stroke:#e94560,color:#e0e0e0
    style Fusion fill:#1f4068,stroke:#1b1b2f,color:#e0e0e0
    style Planning fill:#162447,stroke:#1b1b2f,color:#e0e0e0
    style Control fill:#1a1a2e,stroke:#e94560,color:#e0e0e0
    style Features fill:#1f4068,stroke:#1b1b2f,color:#e0e0e0
    style Core fill:#162447,stroke:#1b1b2f,color:#e0e0e0
```

---

## 3. Module Breakdown

### 3.1 Simulation Layer — `antigravity.simulation`

| Module | File | Responsibility |
|---|---|---|
| **CARLA Bridge** | `carla_bridge.py` | Manages connection lifecycle, world/map setup, weather, traffic, and tick synchronization with the CARLA server. |
| **Sensor Manager** | `sensor_manager.py` | Spawns, configures, and collects data from virtual sensors (cameras, LiDAR, radar, GNSS, IMU). Publishes raw frames to the perception layer via callbacks. |
| **Ego Vehicle** | `ego_vehicle.py` | Spawns and manages the ego vehicle actor, applies control commands, and reads vehicle telemetry (speed, heading, location). |

### 3.2 Perception Layer — `antigravity.perception`

| Module | File | Responsibility |
|---|---|---|
| **Lane Detection** | `lane_detector.py` | Processes front-camera images using edge detection (Canny) and Hough transforms, then fits polynomial lane curves. Outputs lane line coefficients and deviation from center. |
| **Traffic Sign Recognition** | `sign_recognizer.py` | Classifies traffic signs from cropped ROI patches using a CNN (MobileNetV2 fine-tuned on GTSRB). Outputs sign class, confidence, and bounding box. |
| **Pedestrian Detection** | `pedestrian_detector.py` | Runs YOLOv8-nano on camera frames to detect pedestrians. Outputs bounding boxes, confidence scores, and estimated distance. |
| **Vehicle Detection** | `vehicle_detector.py` | Runs YOLOv8-nano to detect surrounding vehicles. Outputs bounding boxes, tracking IDs (via DeepSORT), relative velocity, and distance. |
| **Sensor Fusion** | `fusion.py` | Fuses perception outputs into a unified **World Model** — a timestamped snapshot of lanes, objects, and ego state. Performs coordinate transforms and temporal smoothing. |

### 3.3 Planning Layer — `antigravity.planning`

| Module | File | Responsibility |
|---|---|---|
| **Behavioral Planner** | `behavioral_planner.py` | Implements a hierarchical finite-state machine (FSM) with states: `LANE_FOLLOW`, `LANE_CHANGE`, `STOP`, `EMERGENCY_BRAKE`, `JUNCTION_HANDLING`. Transitions based on World Model events. |
| **Path Planner** | `path_planner.py` | Generates smooth, drivable trajectories using cubic spline interpolation along CARLA waypoints. Applies safety corridors and dynamic re-planning when obstacles appear. |

### 3.4 Control Layer — `antigravity.control`

| Module | File | Responsibility |
|---|---|---|
| **Longitudinal Controller** | `longitudinal.py` | PID controller managing throttle and brake to track a target speed profile. Includes comfort-tuned acceleration limits. |
| **Lateral Controller** | `lateral.py` | Stanley controller (or Pure Pursuit fallback) for steering angle computation based on cross-track error and heading error. |
| **Vehicle Command Interface** | `vehicle_command.py` | Translates high-level `(throttle, steer, brake)` tuples into a `carla.VehicleControl` object and sends it through the bridge. |

### 3.5 Feature Layer — `antigravity.features`

| Module | File | Responsibility |
|---|---|---|
| **Basic Autopilot** | `autopilot.py` | Orchestrates the full sense → plan → act pipeline for autonomous highway driving. Manages activation conditions, fallback, and driver override. |
| **Traffic Jam Assist (TJA)** | `traffic_jam_assist.py` | Low-speed (< 60 km/h) autonomous driving in congested traffic. Implements adaptive cruise control + lane centering with stop-and-go capability. |

### 3.6 Core Services — `antigravity.core`

| Module | File | Responsibility |
|---|---|---|
| **Engine** | `engine.py` | Main event loop. Orchestrates the tick cycle: `sense → perceive → plan → act` at a configurable frequency (default 20 Hz). |
| **Event Bus** | `event_bus.py` | Pub/sub message bus for decoupled inter-module communication. Supports synchronous and asynchronous handlers. |
| **Config Manager** | `config.py` | Loads and validates YAML configs. Provides typed access via `dataclasses`. Supports per-environment overrides. |
| **Logger** | `logger.py` | Structured JSON logging with configurable levels and sinks (console, file, telemetry). |

### 3.7 Common Utilities — `antigravity.common`

| Module | File | Responsibility |
|---|---|---|
| **Data Classes** | `data_classes.py` | Shared data models: `LaneInfo`, `DetectedObject`, `EgoState`, `WorldSnapshot`, `TrajectoryPoint`, `VehicleCommand`. |
| **Constants** | `constants.py` | System-wide constants: sensor parameters, PID defaults, detection thresholds, FSM state names. |
| **Math Utilities** | `math_utils.py` | Coordinate transforms, angle normalization, distance calculations, smoothing filters. |

---

## 4. Data Flow

```mermaid
sequenceDiagram
    participant CARLA as CARLA Simulator
    participant Bridge as CARLA Bridge
    participant SM as Sensor Manager
    participant Perc as Perception Modules
    participant Fuse as Sensor Fusion
    participant BP as Behavioral Planner
    participant PP as Path Planner
    participant Ctrl as Controllers
    participant Ego as Ego Vehicle

    Note over CARLA,Ego: One Tick Cycle (~50ms at 20 Hz)

    CARLA->>Bridge: world.tick()
    Bridge->>SM: Distribute sensor data
    SM->>Perc: Camera frames, LiDAR point clouds

    par Parallel Perception
        Perc->>Perc: Lane Detection
        Perc->>Perc: Sign Recognition
        Perc->>Perc: Pedestrian Detection
        Perc->>Perc: Vehicle Detection
    end

    Perc->>Fuse: Detection results
    Fuse->>Fuse: Build WorldSnapshot
    Fuse->>BP: WorldSnapshot

    BP->>BP: Evaluate FSM transitions
    BP->>PP: Desired behavior + target waypoints
    PP->>PP: Generate trajectory
    PP->>Ctrl: Trajectory points

    par Parallel Control
        Ctrl->>Ctrl: Longitudinal PID → throttle/brake
        Ctrl->>Ctrl: Lateral Stanley → steering
    end

    Ctrl->>Ego: VehicleCommand
    Ego->>CARLA: carla.VehicleControl(throttle, steer, brake)
```

### Key Data Contracts

| Boundary | Payload | Format |
|---|---|---|
| Sensor Manager → Perception | Raw camera BGR frame | `np.ndarray (H×W×3, uint8)` |
| Sensor Manager → Perception | LiDAR point cloud | `np.ndarray (N×4, float32)` — x, y, z, intensity |
| Perception → Fusion | Detection result | `DetectedObject(class, bbox, confidence, distance)` |
| Perception → Fusion | Lane info | `LaneInfo(left_poly, right_poly, center_offset)` |
| Fusion → Planner | World snapshot | `WorldSnapshot(ego_state, lanes, objects, timestamp)` |
| Planner → Control | Trajectory | `List[TrajectoryPoint(x, y, speed, heading)]` |
| Control → Bridge | Command | `VehicleCommand(throttle, steer, brake, hand_brake)` |

---

## 5. Technology Stack

| Category | Technology | Justification |
|---|---|---|
| **Language** | Python 3.10+ | Rapid prototyping, rich ML ecosystem, CARLA's native Python API |
| **Simulator** | CARLA 0.9.15 | Open-source, high-fidelity urban driving simulator with sensor suite, traffic, and weather support |
| **Object Detection** | YOLOv8 (Ultralytics) | State-of-the-art real-time detection, PyTorch native, easy fine-tuning |
| **Sign Classification** | MobileNetV2 (torchvision) | Lightweight CNN suitable for single-class ROI classification |
| **Lane Detection** | OpenCV | Industry-standard CV library; Canny + HoughLines is computationally cheap and well-understood |
| **Tracking** | DeepSORT | Adds identity persistence across frames; lightweight and proven |
| **Path Planning** | scipy.interpolate | Cubic spline fitting for smooth trajectories; no external dependency |
| **Control** | simple-pid | Minimal, well-tested PID library; or custom for full control |
| **Configuration** | PyYAML + dataclasses | Human-readable configs with typed validation |
| **Logging** | structlog | Structured, JSON-serializable logging with context binding |
| **Testing** | pytest + pytest-cov | De facto standard for Python; coverage tracking built-in |
| **Linting** | ruff | Ultra-fast linter and formatter; replaces flake8 + isort + black |
| **Typing** | mypy | Static type checking for safer refactors |
| **Async (optional)** | asyncio | Python-native async for non-blocking I/O when scaling to real hardware |
| **Visualization** | Pygame / OpenCV HUD | Lightweight overlays for debugging lane lines, bboxes, and vehicle state |

---

## 6. Configuration Schema

```yaml
# configs/default.yaml
simulation:
  host: "localhost"
  port: 2000
  timeout: 10.0
  sync_mode: true
  tick_rate: 20            # Hz
  map: "Town03"
  weather: "ClearNoon"

sensors:
  front_camera:
    type: "rgb"
    width: 1280
    height: 720
    fov: 110
    position: [1.5, 0.0, 2.4]
  lidar:
    type: "lidar"
    channels: 32
    range: 50.0
    points_per_second: 100000
    position: [0.0, 0.0, 2.5]

perception:
  lane_detection:
    canny_low: 50
    canny_high: 150
    hough_threshold: 50
  object_detection:
    model: "yolov8n.pt"
    confidence_threshold: 0.5
    nms_iou: 0.45
  sign_recognition:
    model: "mobilenetv2_gtsrb.pth"
    input_size: 48

planning:
  fsm_default_state: "LANE_FOLLOW"
  replan_interval: 0.5     # seconds
  safety_margin: 2.0       # meters

control:
  longitudinal:
    kp: 1.0
    ki: 0.1
    kd: 0.05
    max_throttle: 0.75
    max_brake: 0.3
  lateral:
    controller: "stanley"   # or "pure_pursuit"
    k_stanley: 0.5
    k_soft: 1.0

features:
  autopilot:
    enabled: true
    max_speed: 90           # km/h
  traffic_jam_assist:
    enabled: true
    max_speed: 60           # km/h
    min_gap: 3.0            # meters
```

---

## 7. Folder Structure

```
Car/
├── README.md
├── pyproject.toml
├── configs/
│   ├── default.yaml
│   └── carla_towns/
│       ├── town03.yaml
│       └── town05.yaml
├── docs/
│   └── architecture.md          ← this document
├── scripts/
│   ├── run_autopilot.py         # Entry: launch full autopilot
│   ├── run_perception_debug.py  # Entry: perception-only visualization
│   └── run_tja.py               # Entry: traffic jam assist demo
├── antigravity/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── engine.py
│   │   ├── event_bus.py
│   │   ├── config.py
│   │   └── logger.py
│   ├── simulation/
│   │   ├── __init__.py
│   │   ├── carla_bridge.py
│   │   ├── sensor_manager.py
│   │   └── ego_vehicle.py
│   ├── perception/
│   │   ├── __init__.py
│   │   ├── lane_detector.py
│   │   ├── sign_recognizer.py
│   │   ├── pedestrian_detector.py
│   │   ├── vehicle_detector.py
│   │   └── fusion.py
│   ├── planning/
│   │   ├── __init__.py
│   │   ├── behavioral_planner.py
│   │   └── path_planner.py
│   ├── control/
│   │   ├── __init__.py
│   │   ├── longitudinal.py
│   │   ├── lateral.py
│   │   └── vehicle_command.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── autopilot.py
│   │   └── traffic_jam_assist.py
│   └── common/
│       ├── __init__.py
│       ├── data_classes.py
│       ├── constants.py
│       └── math_utils.py
├── tests/
│   ├── __init__.py
│   ├── test_lane_detector.py
│   ├── test_behavioral_planner.py
│   ├── test_controllers.py
│   └── conftest.py
├── models/
│   └── .gitkeep               # Pre-trained weights go here
└── .gitignore
```

---

## 8. Design Principles

1. **Modularity** — Each layer and module has a single responsibility with clean interfaces defined by data classes. Modules can be tested, replaced, or upgraded independently.
2. **Deterministic Ticking** — CARLA runs in synchronous mode. The engine controls the tick, ensuring reproducible results and eliminating race conditions.
3. **Configuration-Driven** — All tunable parameters live in YAML files, not in source code. This enables rapid experimentation without code changes.
4. **Event-Driven Communication** — The Event Bus decouples producers from consumers. Adding a new perception module requires zero changes to the planner.
5. **Graceful Degradation** — If a perception module fails or times out, the system falls back to the last known world state with an exponentially decaying confidence score.
6. **Testability** — Every module accepts its dependencies via constructor injection, enabling unit testing with mocked sensors and world states.

---

## 9. Future Extensions

| Extension | How It Fits |
|---|---|
| **Real Hardware** | Swap `antigravity.simulation` for a ROS 2 bridge; all other layers stay unchanged |
| **Multi-Agent** | Add `antigravity.communication` for V2X messaging; Behavioral Planner consumes V2X events via the Event Bus |
| **Reinforcement Learning** | Wrap the engine as a Gymnasium environment; expose `WorldSnapshot` as observation and `VehicleCommand` as action |
| **Dashboard / UI** | Add a FastAPI + WebSocket server that subscribes to the Event Bus and streams telemetry to a React dashboard |
| **Model Registry** | Integrate MLflow for versioning perception models; `Config.model` points to a registry URI instead of a local path |

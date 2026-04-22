# 🚗 Antigravity — AI-Powered ADAS

**Advanced Driver Assistance System integrated with CARLA Simulator**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CARLA 0.9.15](https://img.shields.io/badge/CARLA-0.9.15-green.svg)](https://carla.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

---

## Features

| Feature | Description |
|---|---|
| 🛣️ **Lane Detection** | Real-time lane line detection using Canny + Hough + polynomial fitting |
| 🚦 **Traffic Sign Recognition** | MobileNetV2 classifier trained on GTSRB dataset |
| 🚶 **Pedestrian Detection** | YOLOv8-nano person detection with distance estimation |
| 🚙 **Vehicle Detection** | YOLOv8-nano vehicle detection with multi-class support |
| 🚗 **Traffic Jam Assist** | Adaptive cruise control with stop-and-go for congested traffic |
| 🤖 **Basic Autopilot** | Full sense → plan → act pipeline for autonomous driving |

---

## Architecture

The system follows a **layered, modular architecture**:

```
Sensors → Perception → Fusion → Planning → Control → Actuators
```

See [docs/architecture.md](docs/architecture.md) for the full system design including diagrams, module breakdown, and data flow.

---

## Quick Start

### Prerequisites

- Python 3.10+
- [CARLA Simulator 0.9.15](https://carla.readthedocs.io/en/latest/start_quickstart/)
- NVIDIA GPU recommended (for real-time inference)

### Installation

```bash
# Clone the repo
git clone <repo-url> && cd Car

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e ".[dev]"
```

### Running

1. **Start CARLA Server** (in a separate terminal):
   ```bash
   ./CarlaUE4.sh -quality-level=Low -RenderOffScreen
   ```

2. **Launch Autopilot**:
   ```bash
   python scripts/run_autopilot.py --config configs/default.yaml
   ```

3. **Perception Debug Mode** (visual overlays):
   ```bash
   python scripts/run_perception_debug.py
   ```

4. **Traffic Jam Assist Demo**:
   ```bash
   python scripts/run_tja.py
   ```

---

## Project Structure

```
Car/
├── antigravity/          # Main Python package
│   ├── common/           # Shared data classes, constants, math utilities
│   ├── core/             # Engine, event bus, config manager, logger
│   ├── simulation/       # CARLA bridge, sensor manager, ego vehicle
│   ├── perception/       # Lane, sign, pedestrian, vehicle detection + fusion
│   ├── planning/         # Behavioral planner (FSM) + path planner (spline)
│   ├── control/          # PID longitudinal + Stanley lateral controllers
│   └── features/         # Autopilot, Traffic Jam Assist
├── configs/              # YAML configuration files
├── scripts/              # Entry-point scripts
├── tests/                # Unit tests (pytest)
├── models/               # Pre-trained weights (.gitkeep)
└── docs/                 # Architecture documentation
```

---

## Configuration

All parameters are defined in `configs/default.yaml`. Override per town:

```bash
python scripts/run_autopilot.py --config configs/carla_towns/town05.yaml
```

---

## Testing

```bash
pytest                    # Run all tests
pytest --cov              # With coverage
ruff check antigravity/   # Lint
mypy antigravity/         # Type check
```

---

## Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.10+ |
| Simulator | CARLA 0.9.15 |
| Detection | YOLOv8 (Ultralytics) |
| Classification | MobileNetV2 (torchvision) |
| Lane Detection | OpenCV |
| Path Planning | scipy (cubic splines) |
| Control | PID + Stanley controller |
| Config | PyYAML + dataclasses |
| Logging | structlog |
| Testing | pytest |

---

## License

MIT — See [LICENSE](LICENSE) for details.

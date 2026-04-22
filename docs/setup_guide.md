# 🛠️ Antigravity ADAS — Development Environment Setup Guide

> **Version:** 1.0.0 | **Last Updated:** 2026-03-17  
> **Target OS:** macOS / Ubuntu 20.04+ / Windows 10+  
> **Estimated Time:** ~30 minutes

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Python Environment Setup](#2-python-environment-setup)
3. [Project Installation](#3-project-installation)
4. [CARLA Simulator Setup](#4-carla-simulator-setup)
5. [GPU & CUDA Setup (Optional)](#5-gpu--cuda-setup-optional)
6. [Verification](#6-verification)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. Prerequisites

Before starting, make sure you have the following installed:

| Tool | Minimum Version | Check Command | Purpose |
|---|---|---|---|
| **Python** | 3.10+ | `python3 --version` | Runtime |
| **pip** | 23.0+ | `pip --version` | Package manager |
| **Git** | 2.30+ | `git --version` | Version control |
| **Homebrew** *(macOS only)* | latest | `brew --version` | System packages |

### Installing Python 3.10+

<details>
<summary><strong>macOS</strong></summary>

```bash
# Install via Homebrew (recommended)
brew install python@3.12

# Verify
python3 --version
# Expected: Python 3.12.x
```
</details>

<details>
<summary><strong>Ubuntu / Debian</strong></summary>

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv python3.12-dev python3-pip

# Verify
python3.12 --version
```
</details>

<details>
<summary><strong>Windows</strong></summary>

1. Download the installer from [python.org](https://www.python.org/downloads/)
2. **Check** ✅ "Add Python to PATH" during installation
3. Open a new terminal and verify:
   ```powershell
   python --version
   ```
</details>

---

## 2. Python Environment Setup

### Step 2.1 — Clone the Project

```bash
cd ~/Desktop
git clone <your-repo-url> Car
cd Car
```

> If you already have the project, just navigate to it:
> ```bash
> cd ~/Desktop/Car
> ```

### Step 2.2 — Create a Virtual Environment

A virtual environment isolates the project's dependencies from your system Python.

```bash
# Create the virtual environment
python3 -m venv .venv

# Activate it
# macOS / Linux:
source .venv/bin/activate

# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

# Windows (CMD):
# .venv\Scripts\activate.bat
```

> 💡 **How do I know it's active?**  
> Your terminal prompt will show `(.venv)` at the beginning:
> ```
> (.venv) user@machine:~/Desktop/Car$
> ```

### Step 2.3 — Upgrade pip

```bash
pip install --upgrade pip setuptools wheel
```

---

## 3. Project Installation

### Step 3.1 — Install the Project + All Dependencies

```bash
# Install in editable mode with dev dependencies
pip install -e ".[dev]"
```

This single command installs **everything**:

| Category | Packages |
|---|---|
| **Core** | `numpy`, `opencv-python`, `PyYAML`, `structlog`, `scipy`, `simple-pid`, `pygame` |
| **Deep Learning** | `torch`, `torchvision`, `ultralytics` (YOLOv8) |
| **Development** | `pytest`, `pytest-cov`, `ruff`, `mypy` |

### Step 3.2 — Verify Python Dependencies

```bash
# Quick check that all critical imports work
python3 -c "
import numpy; print(f'✅ NumPy       {numpy.__version__}')
import cv2;   print(f'✅ OpenCV      {cv2.__version__}')
import torch;  print(f'✅ PyTorch     {torch.__version__}')
import ultralytics; print(f'✅ Ultralytics {ultralytics.__version__}')
import yaml;  print(f'✅ PyYAML      {yaml.__version__}')
import structlog; print(f'✅ structlog   {structlog.__version__}')
print()
print(f'🖥️  CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'🎮 GPU: {torch.cuda.get_device_name(0)}')
"
```

**Expected output:**
```
✅ NumPy       1.26.x
✅ OpenCV      4.9.x
✅ PyTorch     2.x.x
✅ Ultralytics 8.x.x
✅ PyYAML      6.x
✅ structlog   24.x.x

🖥️  CUDA Available: True/False
```

---

## 4. CARLA Simulator Setup

### Step 4.1 — Download CARLA

> **Required Version:** CARLA 0.9.15

| Platform | Download |
|---|---|
| **Linux** | [CARLA_0.9.15_Linux.tar.gz](https://github.com/carla-simulator/carla/releases/tag/0.9.15/) |
| **Windows** | [CARLA_0.9.15_Windows.zip](https://github.com/carla-simulator/carla/releases/tag/0.9.15/) |

```bash
# Linux example
mkdir -p ~/carla && cd ~/carla
wget https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.15.tar.gz
tar -xzf CARLA_0.9.15.tar.gz
```

### Step 4.2 — Install the CARLA Python API

The CARLA Python client library is bundled with the simulator download.

```bash
# Navigate to the CARLA PythonAPI directory
cd ~/carla/CARLA_0.9.15/PythonAPI/carla/dist

# Find the correct .whl or .egg file for your Python version
ls *.whl 2>/dev/null || ls *.egg 2>/dev/null

# Install the wheel (adjust filename to match your Python version)
pip install carla-0.9.15-cp310-cp310-linux_x86_64.whl

# OR if only .egg is available:
# pip install carla-0.9.15-py3.10-linux-x86_64.egg
```

> ⚠️ **If no matching wheel exists for your Python version**, you can install the `carla` pip package:
> ```bash
> pip install carla==0.9.15
> ```

### Step 4.3 — Start the CARLA Server

Open a **new terminal** (keep it running while developing):

```bash
# Linux
cd ~/carla/CARLA_0.9.15
./CarlaUE4.sh -quality-level=Low

# With off-screen rendering (no display needed):
./CarlaUE4.sh -quality-level=Low -RenderOffScreen

# Windows
cd C:\carla\CARLA_0.9.15
CarlaUE4.exe -quality-level=Low
```

**Quality levels:**
| Flag | GPU Load | Use Case |
|---|---|---|
| `-quality-level=Low` | Light | Development & testing |
| `-quality-level=Epic` | Heavy | Final demos & screenshots |
| `-RenderOffScreen` | Minimal | Headless / CI servers |

### Step 4.4 — Verify CARLA Connection

With the CARLA server running, test the connection:

```bash
python3 -c "
import carla

client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()
map_name = world.get_map().name

print(f'✅ Connected to CARLA server')
print(f'📍 Map: {map_name}')
print(f'🌡️  Weather: {world.get_weather()}')
print(f'🚗 Vehicles available: {len(world.get_blueprint_library().filter(\"vehicle.*\"))}')
"
```

---

## 5. GPU & CUDA Setup (Optional)

GPU acceleration significantly speeds up YOLOv8 and MobileNetV2 inference.

### Check NVIDIA Driver

```bash
nvidia-smi
```

### Install PyTorch with CUDA

If `torch.cuda.is_available()` returned `False` but you have an NVIDIA GPU:

```bash
# Uninstall CPU-only PyTorch
pip uninstall torch torchvision -y

# Install CUDA-enabled PyTorch (CUDA 12.1 example)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Verify
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

> 💡 Visit [pytorch.org/get-started](https://pytorch.org/get-started/locally/) to get the exact command for your CUDA version.

### Update Config for GPU

Edit `configs/default.yaml`:

```yaml
perception:
  object_detection:
    device: "cuda"    # Change from "cpu" to "cuda"
```

---

## 6. Verification

### 6.1 — Run the Verification Script

We provide a one-command health check:

```bash
python3 scripts/verify_setup.py
```

### 6.2 — Run the Test Suite

```bash
# Run all unit tests
pytest

# With verbose output
pytest -v

# With coverage report
pytest --cov=antigravity --cov-report=term-missing
```

### 6.3 — Run the Linter and Type Checker

```bash
# Lint with ruff
ruff check antigravity/

# Type check with mypy
mypy antigravity/
```

### 6.4 — Test the Full Pipeline (Requires CARLA)

With the CARLA server running:

```bash
# Perception debug mode — visual overlays, no vehicle control
python3 scripts/run_perception_debug.py

# Full autopilot
python3 scripts/run_autopilot.py --config configs/default.yaml

# Traffic Jam Assist
python3 scripts/run_tja.py
```

---

## 7. Troubleshooting

### Common Issues

<details>
<summary><strong>❌ <code>ModuleNotFoundError: No module named 'carla'</code></strong></summary>

The CARLA Python API is not installed in your virtual environment.

```bash
# Option 1: Install from pip
pip install carla==0.9.15

# Option 2: Install from the CARLA download
pip install ~/carla/CARLA_0.9.15/PythonAPI/carla/dist/carla-*.whl
```
</details>

<details>
<summary><strong>❌ <code>RuntimeError: CUDA out of memory</code></strong></summary>

YOLOv8 or PyTorch is running out of GPU memory.

```bash
# Switch to CPU in config
# configs/default.yaml → perception.object_detection.device: "cpu"

# Or use a smaller model
# perception.object_detection.model: "yolov8n.pt"  (nano — smallest)
```
</details>

<details>
<summary><strong>❌ <code>ConnectionRefusedError</code> when connecting to CARLA</strong></summary>

The CARLA server is not running or is on a different port.

```bash
# Start the server first:
cd ~/carla/CARLA_0.9.15 && ./CarlaUE4.sh

# Check if port 2000 is in use:
lsof -i :2000    # macOS/Linux
netstat -an | findstr 2000   # Windows
```
</details>

<details>
<summary><strong>❌ <code>ImportError: libGL.so.1</code> (Linux headless)</strong></summary>

OpenCV needs display libraries even for headless processing.

```bash
sudo apt install -y libgl1-mesa-glx libglib2.0-0

# Or use headless OpenCV:
pip uninstall opencv-python -y
pip install opencv-python-headless
```
</details>

<details>
<summary><strong>❌ PyTorch installs CPU-only version on macOS</strong></summary>

macOS Apple Silicon uses MPS (Metal Performance Shaders), not CUDA.

```bash
# Check MPS availability
python3 -c "import torch; print(torch.backends.mps.is_available())"

# Update config to use MPS
# configs/default.yaml → perception.object_detection.device: "mps"
```
</details>

---

## Quick Reference Card

```bash
# ─── Daily Workflow ──────────────────────────────────────
cd ~/Desktop/Car
source .venv/bin/activate          # Activate environment

# Terminal 1: Start CARLA
~/carla/CARLA_0.9.15/./CarlaUE4.sh -quality-level=Low

# Terminal 2: Run Antigravity
python scripts/run_autopilot.py    # Full autopilot
python scripts/run_perception_debug.py  # Debug view
python scripts/run_tja.py          # Traffic jam assist

# ─── Testing & Quality ──────────────────────────────────
pytest -v                          # Run tests
ruff check antigravity/            # Lint
mypy antigravity/                  # Type check

# ─── Deactivate ─────────────────────────────────────────
deactivate                         # Leave virtual environment
```

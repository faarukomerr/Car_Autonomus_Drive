#!/usr/bin/env python3
"""
verify_setup.py — Environment health check for the Antigravity ADAS project.

Checks all required dependencies, optional GPU availability, CARLA connectivity,
and project configuration. Run this after completing the setup guide.

Usage:
    python scripts/verify_setup.py
"""

from __future__ import annotations

import importlib
import sys


# ─── Formatting ───────────────────────────────────────────────────────────────

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

PASS = f"{GREEN}✅ PASS{RESET}"
FAIL = f"{RED}❌ FAIL{RESET}"
WARN = f"{YELLOW}⚠️  WARN{RESET}"


def header(title: str) -> None:
    print(f"\n{BOLD}{CYAN}{'═' * 60}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{'═' * 60}{RESET}\n")


# ─── Check Functions ──────────────────────────────────────────────────────────

results: dict[str, bool] = {}


def check_python_version() -> None:
    """Verify Python >= 3.10."""
    v = sys.version_info
    ok = v.major == 3 and v.minor >= 10
    status = PASS if ok else FAIL
    results["Python Version"] = ok
    print(f"  {status}  Python {v.major}.{v.minor}.{v.micro}  {'(>= 3.10 required)' if not ok else ''}")


def check_package(name: str, import_name: str | None = None, required: bool = True) -> None:
    """Check if a Python package is importable."""
    mod_name = import_name or name
    try:
        mod = importlib.import_module(mod_name)
        version = getattr(mod, "__version__", "unknown")
        print(f"  {PASS}  {name:<20s}  v{version}")
        results[name] = True
    except ImportError:
        if required:
            print(f"  {FAIL}  {name:<20s}  NOT INSTALLED")
            results[name] = False
        else:
            print(f"  {WARN}  {name:<20s}  not installed (optional)")
            results[name] = True  # optional, don't count as failure


def check_gpu() -> None:
    """Check GPU/CUDA availability."""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            cuda_version = torch.version.cuda
            print(f"  {PASS}  CUDA Available       GPU: {gpu_name} (CUDA {cuda_version})")
            results["GPU (CUDA)"] = True
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print(f"  {PASS}  MPS Available        Apple Silicon GPU acceleration")
            results["GPU (MPS)"] = True
        else:
            print(f"  {WARN}  No GPU detected      CPU-only mode (slower inference)")
            results["GPU"] = True  # Not a failure, just slower
    except ImportError:
        print(f"  {FAIL}  PyTorch not installed — cannot check GPU")
        results["GPU"] = False


def check_carla() -> None:
    """Check CARLA Python API and server connectivity."""
    try:
        import carla
        print(f"  {PASS}  CARLA API            imported successfully")
        results["CARLA API"] = True
    except ImportError:
        print(f"  {FAIL}  CARLA API            NOT INSTALLED")
        print(f"         Run: pip install carla==0.9.15")
        results["CARLA API"] = False
        return

    # Try connecting to the server
    try:
        client = carla.Client("localhost", 2000)
        client.set_timeout(3.0)
        world = client.get_world()
        map_name = world.get_map().name
        print(f"  {PASS}  CARLA Server         connected (map: {map_name})")
        results["CARLA Server"] = True
    except Exception:
        print(f"  {WARN}  CARLA Server         not running on localhost:2000")
        print(f"         Start it with: ./CarlaUE4.sh -quality-level=Low")
        results["CARLA Server"] = True  # Not a setup failure


def check_project_structure() -> None:
    """Verify key project files exist."""
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    critical_files = [
        "pyproject.toml",
        "configs/default.yaml",
        "antigravity/__init__.py",
        "antigravity/core/engine.py",
        "antigravity/perception/lane_detector.py",
        "antigravity/planning/behavioral_planner.py",
        "antigravity/control/longitudinal.py",
        "antigravity/features/autopilot.py",
    ]

    all_ok = True
    for f in critical_files:
        path = project_root / f
        if path.exists():
            print(f"  {PASS}  {f}")
        else:
            print(f"  {FAIL}  {f}  — MISSING")
            all_ok = False

    results["Project Structure"] = all_ok


def check_config() -> None:
    """Try loading the default config."""
    try:
        from antigravity.core.config import ConfigManager

        config = ConfigManager()
        tick_rate = config.get("simulation.tick_rate")
        map_name = config.get("simulation.map")
        print(f"  {PASS}  Config loaded         tick_rate={tick_rate}, map={map_name}")
        results["Config"] = True
    except Exception as e:
        print(f"  {FAIL}  Config load failed    {e}")
        results["Config"] = False


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"\n{BOLD}🚗 Antigravity ADAS — Environment Verification{RESET}")
    print(f"   Python {sys.version.split()[0]} on {sys.platform}\n")

    header("1. Python Version")
    check_python_version()

    header("2. Core Dependencies")
    check_package("NumPy", "numpy")
    check_package("OpenCV", "cv2")
    check_package("PyYAML", "yaml")
    check_package("SciPy", "scipy")
    check_package("structlog")
    check_package("Pygame", "pygame")

    header("3. Deep Learning")
    check_package("PyTorch", "torch")
    check_package("TorchVision", "torchvision")
    check_package("Ultralytics", "ultralytics")

    header("4. GPU Acceleration")
    check_gpu()

    header("5. CARLA Simulator")
    check_carla()

    header("6. Development Tools")
    check_package("pytest", required=False)
    check_package("ruff", required=False)
    check_package("mypy", required=False)

    header("7. Project Structure")
    check_project_structure()

    header("8. Configuration")
    check_config()

    # ── Summary ──

    total = len(results)
    passed = sum(1 for v in results.values() if v)
    failed = total - passed

    print(f"\n{BOLD}{'═' * 60}{RESET}")
    if failed == 0:
        print(f"\n  {GREEN}{BOLD}🎉 ALL CHECKS PASSED ({passed}/{total}){RESET}")
        print(f"  Your environment is ready for Antigravity development!\n")
    else:
        print(f"\n  {RED}{BOLD}⚠️  {failed} CHECK(S) FAILED ({passed}/{total} passed){RESET}")
        print(f"  Review the failures above and consult docs/setup_guide.md\n")
        for name, ok in results.items():
            if not ok:
                print(f"    {RED}✗{RESET} {name}")
        print()

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()

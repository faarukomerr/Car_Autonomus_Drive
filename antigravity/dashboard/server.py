"""
antigravity.dashboard.server — FastAPI real-time ADAS monitoring dashboard.

Endpoints:
    GET  /                   → Dashboard HTML page
    GET  /api/status         → Current system status JSON
    WS   /ws/telemetry       → Real-time telemetry stream (JSON at 20 Hz)
    WS   /ws/camera          → Real-time camera MJPEG stream
    POST /api/command         → Send a manual command to the system

Architecture:
    ┌──────────────┐     WebSocket      ┌──────────────────┐
    │  ADAS Engine │ ──────────────────▶ │  FastAPI Server  │
    │  (tick loop) │     telemetry +     │                  │
    │              │     camera frames   │  /ws/telemetry   │
    └──────────────┘                     │  /ws/camera      │
                                         └──────┬───────────┘
                                                │
                                         ┌──────▼───────────┐
                                         │  Browser Client  │
                                         │  (HTML + JS)     │
                                         └──────────────────┘
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse, FileResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn
except ImportError:
    raise ImportError(
        "Dashboard requires FastAPI + uvicorn. Install with:\n"
        "  pip install fastapi uvicorn[standard]"
    )

import structlog

logger = structlog.get_logger(__name__)

DASHBOARD_DIR = Path(__file__).parent
STATIC_DIR = DASHBOARD_DIR / "static"


# ─── Telemetry Data Store ────────────────────────────────────────────────────


@dataclass
class TelemetryFrame:
    """Single telemetry snapshot pushed to all connected clients."""
    timestamp: float = 0.0
    tick: int = 0
    # Ego state
    speed_kmh: float = 0.0
    speed_ms: float = 0.0
    acceleration: float = 0.0
    steering: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    position_x: float = 0.0
    position_y: float = 0.0
    heading_deg: float = 0.0
    # Decision
    driving_state: str = "LANE_FOLLOW"
    active_rule: str = "default"
    target_speed_kmh: float = 0.0
    decision_reason: str = ""
    decision_confidence: float = 1.0
    # Detections
    num_pedestrians: int = 0
    num_vehicles: int = 0
    num_signs: int = 0
    nearest_obstacle_m: float = 100.0
    # Lanes
    lane_detected: bool = False
    center_offset: float = 0.0
    curvature: float = 0.0
    # Performance
    fps: float = 0.0
    inference_ms: float = 0.0
    # Events
    collisions: int = 0
    lane_invasions: int = 0


class TelemetryStore:
    """Thread-safe store for the latest telemetry data and camera frame."""

    def __init__(self) -> None:
        self._telemetry = TelemetryFrame()
        self._camera_frame: Optional[np.ndarray] = None
        self._history: List[Dict[str, Any]] = []
        self._max_history = 200

    def update(self, frame: TelemetryFrame) -> None:
        self._telemetry = frame
        self._history.append({
            "tick": frame.tick,
            "speed": frame.speed_kmh,
            "throttle": frame.throttle,
            "brake": frame.brake,
            "steering": frame.steering,
            "offset": frame.center_offset,
        })
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

    def update_camera(self, frame: np.ndarray) -> None:
        self._camera_frame = frame

    @property
    def current(self) -> TelemetryFrame:
        return self._telemetry

    @property
    def camera_jpeg(self) -> Optional[bytes]:
        if self._camera_frame is None:
            return None
        _, buf = cv2.imencode(".jpg", self._camera_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return buf.tobytes()

    @property
    def history(self) -> List[Dict[str, Any]]:
        return list(self._history)


# ─── Singleton Store ──────────────────────────────────────────────────────────

store = TelemetryStore()


# ─── FastAPI App ──────────────────────────────────────────────────────────────


app = FastAPI(title="Antigravity ADAS Dashboard", version="1.0.0")

# Serve static files
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def dashboard_page():
    """Serve the dashboard HTML page."""
    html_path = DASHBOARD_DIR / "static" / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text())
    return HTMLResponse("<h1>Dashboard files not found. Check static/ directory.</h1>")


@app.get("/api/status")
async def get_status():
    """Get current system status as JSON."""
    t = store.current
    return {
        "status": "running",
        "tick": t.tick,
        "speed_kmh": round(t.speed_kmh, 1),
        "driving_state": t.driving_state,
        "active_rule": t.active_rule,
        "fps": round(t.fps, 1),
        "detections": {
            "pedestrians": t.num_pedestrians,
            "vehicles": t.num_vehicles,
            "signs": t.num_signs,
        },
    }


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket):
    """Stream telemetry data at ~20 Hz via WebSocket."""
    await websocket.accept()
    logger.info("telemetry_ws_connected")

    try:
        while True:
            t = store.current
            payload = {
                "tick": t.tick,
                "speed_kmh": round(t.speed_kmh, 1),
                "speed_ms": round(t.speed_ms, 2),
                "acceleration": round(t.acceleration, 2),
                "steering": round(t.steering, 3),
                "throttle": round(t.throttle, 3),
                "brake": round(t.brake, 3),
                "position": {"x": round(t.position_x, 1), "y": round(t.position_y, 1)},
                "heading_deg": round(t.heading_deg, 1),
                "driving_state": t.driving_state,
                "active_rule": t.active_rule,
                "target_speed_kmh": round(t.target_speed_kmh, 1),
                "decision_reason": t.decision_reason,
                "confidence": round(t.decision_confidence, 2),
                "detections": {
                    "pedestrians": t.num_pedestrians,
                    "vehicles": t.num_vehicles,
                    "signs": t.num_signs,
                    "nearest_m": round(t.nearest_obstacle_m, 1),
                },
                "lane": {
                    "detected": t.lane_detected,
                    "offset": round(t.center_offset, 3),
                    "curvature": round(t.curvature, 5),
                },
                "performance": {
                    "fps": round(t.fps, 1),
                    "inference_ms": round(t.inference_ms, 1),
                },
                "events": {
                    "collisions": t.collisions,
                    "lane_invasions": t.lane_invasions,
                },
            }
            await websocket.send_json(payload)
            await asyncio.sleep(0.05)  # 20 Hz
    except WebSocketDisconnect:
        logger.info("telemetry_ws_disconnected")


@app.websocket("/ws/camera")
async def ws_camera(websocket: WebSocket):
    """Stream camera frames as base64 JPEG via WebSocket."""
    await websocket.accept()
    logger.info("camera_ws_connected")

    try:
        while True:
            jpeg = store.camera_jpeg
            if jpeg is not None:
                b64 = base64.b64encode(jpeg).decode("ascii")
                await websocket.send_text(b64)
            await asyncio.sleep(0.05)  # 20 Hz
    except WebSocketDisconnect:
        logger.info("camera_ws_disconnected")


@app.get("/api/history")
async def get_history():
    """Get telemetry history for charts."""
    return {"history": store.history}


# ─── Runner ───────────────────────────────────────────────────────────────────


def run_dashboard(host: str = "0.0.0.0", port: int = 8080) -> None:
    """Start the dashboard server."""
    print(f"\n🖥  Antigravity Dashboard: http://localhost:{port}\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Antigravity ADAS Dashboard")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--demo", action="store_true", help="Run with simulated data")
    args = parser.parse_args()

    if args.demo:
        import math
        import threading

        def demo_data():
            """Generate simulated telemetry for demo mode."""
            tick = 0
            while True:
                tick += 1
                t = tick * 0.05
                frame = TelemetryFrame(
                    timestamp=t,
                    tick=tick,
                    speed_kmh=40 + 10 * math.sin(t * 0.3),
                    speed_ms=(40 + 10 * math.sin(t * 0.3)) / 3.6,
                    acceleration=3 * math.cos(t * 0.3),
                    steering=0.3 * math.sin(t * 0.5),
                    throttle=max(0, 0.5 + 0.3 * math.sin(t * 0.3)),
                    brake=max(0, -0.3 * math.sin(t * 0.3)),
                    position_x=t * 5,
                    position_y=20 * math.sin(t * 0.1),
                    heading_deg=(math.degrees(math.atan2(math.cos(t * 0.1), 1)) + 360) % 360,
                    driving_state=["LANE_FOLLOW", "TRAFFIC_JAM", "STOP"][tick % 60 // 20],
                    active_rule=["lane_follow", "traffic_jam", "red_light_stop"][tick % 60 // 20],
                    target_speed_kmh=50.0,
                    decision_reason="Demo mode: simulated driving",
                    num_pedestrians=1 if tick % 40 < 10 else 0,
                    num_vehicles=3,
                    num_signs=1 if tick % 60 < 15 else 0,
                    nearest_obstacle_m=15 + 10 * math.sin(t * 0.2),
                    lane_detected=True,
                    center_offset=0.2 * math.sin(t * 0.4),
                    curvature=0.003 * abs(math.sin(t * 0.1)),
                    fps=20.0,
                    inference_ms=8 + 2 * math.sin(t),
                )
                store.update(frame)

                # Generate a demo camera frame
                demo_img = np.zeros((360, 640, 3), dtype=np.uint8)
                demo_img[:] = (30, 30, 40)
                cv2.putText(demo_img, "DEMO MODE", (200, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 200), 2)
                cv2.putText(demo_img, f"Tick {tick} | {frame.speed_kmh:.0f} km/h",
                            (180, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
                store.update_camera(demo_img)

                time.sleep(0.05)

        thread = threading.Thread(target=demo_data, daemon=True)
        thread.start()
        print("📊 Demo mode: generating simulated telemetry")

    run_dashboard(args.host, args.port)

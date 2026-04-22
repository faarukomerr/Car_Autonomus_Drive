"""
scripts.run_db_simulation — Run the backend simulation loop.

Orchestrates the Web Simulation loop:
1. Sync Ego state from Postgres -> DB Perception
2. Run Decision Engine & Controllers
3. Apply vehicle commands and step Ego physics
4. Step NPC vehicles
5. Push state updates to WebSockets (Three.js Frontend)
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from typing import Any

import structlog
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from sqlalchemy import create_engine, text

from antigravity.common.data_classes import EgoState, VehicleCommand
from antigravity.planning.behavioral_planner import BehavioralPlanner
from antigravity.control.longitudinal import LongitudinalController
from antigravity.control.lateral import LateralController
from antigravity.control.vehicle_command import VehicleCommandBuilder
from antigravity.perception.db_perception import DatabasePerception

logger = structlog.get_logger(__name__)

DB_URI = "postgresql://postgres:2003@localhost:5432/antigravity_sim"


# ─── FastAPI Server ──────────────────────────────────────────────────────────

app = FastAPI(title="Antigravity Web Simulation")

# Serve the Three.js frontend statically
app.mount("/static", StaticFiles(directory="/Users/omerfarukcoskun/Desktop/Car/antigravity/dashboard/static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def get_sim_page():
    # Will point to the new 3D simulation page
    with open("/Users/omerfarukcoskun/Desktop/Car/antigravity/dashboard/static/sim.html", "r") as f:
        return f.read()


class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except:
                pass

manager = ConnectionManager()


@app.websocket("/ws/sim")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            try:
                cmd = json.loads(data)
                engine.process_command(cmd)
            except Exception as e:
                logger.error("ws_message_error", error=str(e))
    except WebSocketDisconnect:
        manager.disconnect(websocket)


# ─── Simulation Engine ───────────────────────────────────────────────────────

class SimEngine:
    def __init__(self):
        self.db_engine = create_engine(DB_URI)
        self.perception = DatabasePerception(DB_URI)
        self.planner = BehavioralPlanner()
        self.long_ctrl = LongitudinalController()
        self.lat_ctrl = LateralController()
        
        # Local Ego State
        self.ego = EgoState(x=0.0, y=0.0, yaw=0.0, speed=0.0)
        self.tick = 0
        self.dt = 0.05  # 20 Hz
        self.sim_state = "OFF" # OFF, IDLE, DRIVE

    def step_physics(self, cmd: VehicleCommand):
        """Simple kinematic bicycle model for the Ego vehicle."""
        # Acceleration
        target_accel = 0.0
        if cmd.brake > 0:
            target_accel = -cmd.brake * 8.0  # Max brake decel ~8 m/s^2
        elif cmd.throttle > 0:
            target_accel = cmd.throttle * 4.0 # Max accel ~4 m/s^2
            
        # Add slight drag
        drag = 0.02 * (self.ego.speed ** 2)
        target_accel -= drag
        
        self.ego.speed += target_accel * self.dt
        if self.ego.speed < 0:
            self.ego.speed = 0.0
            
        # Kinematics
        wheelbase = 2.8
        beta = math.atan(0.5 * math.tan(cmd.steer * 0.5)) # 0.5 rad max wheel angle
        
        self.ego.x += self.ego.speed * math.cos(self.ego.yaw + beta) * self.dt
        self.ego.y += self.ego.speed * math.sin(self.ego.yaw + beta) * self.dt
        self.ego.yaw += (self.ego.speed / wheelbase) * math.sin(beta) * self.dt

    def step_npcs(self):
        """Move NPC vehicles in the database."""
        with self.db_engine.begin() as conn:
            # Move straight logic for now
            conn.execute(text("""
                UPDATE dynamic_objects 
                SET x = x + speed * COS(yaw) * :dt,
                    y = y + speed * SIN(yaw) * :dt
                WHERE is_ego = FALSE
            """), {"dt": self.dt})
            
            # Sync ego to DB for viewers
            conn.execute(text("""
                UPDATE dynamic_objects
                SET x = :x, y = :y, yaw = :yaw, speed = :spd
                WHERE is_ego = TRUE
            """), {"x": self.ego.x, "y": self.ego.y, "yaw": self.ego.yaw, "spd": self.ego.speed})

    def process_command(self, cmd: dict):
        action = cmd.get("action")
        if action == "START_ENGINE":
            if self.sim_state == "OFF":
                self.sim_state = "IDLE"
                logger.info("engine_started")
        elif action == "STOP_ENGINE":
            self.sim_state = "OFF"
            logger.info("engine_stopped")
        elif action == "ENGAGE_DRIVE":
            if self.sim_state in ["IDLE", "OFF"]:
                self.sim_state = "DRIVE"
                logger.info("drive_engaged")
        elif action == "PARK":
            if self.sim_state == "DRIVE":
                self.sim_state = "IDLE"
                self.ego.speed = 0.0 # Instant park for simplicity
                logger.info("vehicle_parked")

    async def run_loop(self):
        logger.info("sim_loop_started")
        while True:
            t0 = time.perf_counter()
            self.tick += 1
            
            # 1. Perceive environment from DB
            snapshot = self.perception.perceive(self.ego, self.tick * self.dt)
            
            # 2. Plan
            decision = self.planner.decide(snapshot)
            
            # 3. Control
            throttle, brake = self.long_ctrl.compute(decision.target_speed, self.ego.speed, self.dt)
            # Simplified mock steer
            steer = decision.steer_correction
            cmd = VehicleCommandBuilder.from_controllers(throttle, brake, steer)
            
            # 4. Step Simulation ONLY if in DRIVE
            if self.sim_state == "DRIVE":
                self.step_physics(cmd)
                self.step_npcs()
            
            # 5. Broadcast to Web UI (Three.js)
            with self.db_engine.connect() as conn:
                objs = conn.execute(text("SELECT id, object_class, x, y, yaw, speed FROM dynamic_objects")).fetchall()
                
                # Calculate Distance to Lead Vehicle (simplified: closest vehicle in front)
                min_dist = 999.0
                for o in objs:
                    if o[1] == 'VEHICLE' and o[0] != 1:  # Assuming Ego is id 1 or handle by is_ego query
                        dx = o[2] - self.ego.x
                        dy = o[3] - self.ego.y
                        # Check if roughly in front (using dot product with ego heading)
                        dot = dx * math.cos(self.ego.yaw) + dy * math.sin(self.ego.yaw)
                        if dot > 0:
                            dist = math.sqrt(dx**2 + dy**2)
                            if dist < min_dist:
                                min_dist = dist
                
                lead_dist = min_dist if min_dist < 100.0 else None
                
                state_payload = {
                    "tick": self.tick,
                    "sim_state": self.sim_state,
                    "ego": {
                        "x": self.ego.x, "y": self.ego.y, "yaw": self.ego.yaw, "speed": self.ego.speed,
                        "steer": steer, "throttle": throttle, "brake": brake
                    },
                    "decision": {
                        "state": decision.state.name,
                        "rule": decision.rule_name,
                        "target_speed": decision.target_speed,
                        "reason": decision.reason,
                        "speed_limit": snapshot.speed_limit,
                        "lead_distance": lead_dist
                    },
                    "objects": [{"id": o[0], "cls": o[1], "x": o[2], "y": o[3], "yaw": o[4]} for o in objs]
                }
            await manager.broadcast(json.dumps(state_payload))
            
            # Sleep to maintain 20Hz
            elapsed = time.perf_counter() - t0
            sleep_time = max(0.001, self.dt - elapsed)
            await asyncio.sleep(sleep_time)


engine = SimEngine()

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(engine.run_loop())

if __name__ == "__main__":
    uvicorn.run("scripts.run_db_simulation:app", host="0.0.0.0", port=8090, reload=True)

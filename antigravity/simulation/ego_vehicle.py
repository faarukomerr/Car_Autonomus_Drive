"""
antigravity.simulation.ego_vehicle — Ego vehicle spawning, telemetry, and control.

Manages the player-controlled vehicle in the CARLA world:

    - Spawn at specific or random locations
    - Read complete telemetry (position, speed, acceleration, wheel states)
    - Apply control commands from the planning/control stack
    - Query physics properties (mass, bounding box)
    - Spectator camera following
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import structlog

from antigravity.common.data_classes import EgoState, VehicleCommand

logger = structlog.get_logger(__name__)

try:
    import carla
except ImportError:
    carla = None  # type: ignore[assignment]


# ─── Configuration ────────────────────────────────────────────────────────────


@dataclass
class EgoVehicleConfig:
    """Configuration for the ego vehicle."""
    blueprint_filter: str = "vehicle.tesla.model3"
    # Spawn preference
    spawn_index: int = -1           # -1 = random, otherwise specific index
    # Spectator camera offset
    spectator_offset: Tuple[float, float, float] = (-8.0, 0.0, 5.0)  # x, y, z behind vehicle
    spectator_pitch: float = -15.0  # degrees


# ─── Ego Vehicle ──────────────────────────────────────────────────────────────


class EgoVehicle:
    """
    Manages the ego (player) vehicle in the CARLA simulator.

    Usage:
        ego = EgoVehicle()
        ego.spawn(world)
        state = ego.get_state()         # EgoState
        ego.apply_command(cmd)           # VehicleCommand
        ego.update_spectator(world)     # camera follows car
        ego.destroy()
    """

    def __init__(self, config: Optional[EgoVehicleConfig] = None) -> None:
        self._cfg = config or EgoVehicleConfig()
        self._vehicle: Optional[Any] = None
        self._spawn_transform: Optional[Any] = None

    def spawn(
        self,
        world: Any,
        blueprint_filter: Optional[str] = None,
        spawn_index: Optional[int] = None,
    ) -> None:
        """
        Spawn the ego vehicle in the world.

        Args:
            world: CARLA world object.
            blueprint_filter: Override blueprint (e.g., "vehicle.audi.a2").
            spawn_index: Specific spawn point index, or -1/None for random.
        """
        if carla is None:
            raise RuntimeError("CARLA API not installed.")

        bp_filter = blueprint_filter or self._cfg.blueprint_filter
        idx = spawn_index if spawn_index is not None else self._cfg.spawn_index

        bp_lib = world.get_blueprint_library()
        vehicle_bps = bp_lib.filter(bp_filter)
        if not vehicle_bps:
            # Fallback to any 4-wheeled vehicle
            vehicle_bps = [bp for bp in bp_lib.filter("vehicle.*")
                           if int(bp.get_attribute("number_of_wheels")) >= 4]

        vehicle_bp = vehicle_bps[0]

        # Set a specific color if available
        if vehicle_bp.has_attribute("color"):
            vehicle_bp.set_attribute("color", "0,0,0")  # black

        # Get spawn points
        spawn_points = world.get_map().get_spawn_points()
        if not spawn_points:
            raise RuntimeError("No spawn points available on this map.")

        if 0 <= idx < len(spawn_points):
            spawn_point = spawn_points[idx]
        else:
            spawn_point = random.choice(spawn_points)

        self._vehicle = world.spawn_actor(vehicle_bp, spawn_point)
        self._spawn_transform = spawn_point

        logger.info(
            "ego_spawned",
            blueprint=vehicle_bp.id,
            location=f"({spawn_point.location.x:.1f}, {spawn_point.location.y:.1f}, {spawn_point.location.z:.1f})",
            spawn_index=idx,
        )

    def get_state(self) -> EgoState:
        """
        Read the complete vehicle state.

        Returns:
            EgoState with position, orientation, speed, acceleration, and steering.
        """
        if self._vehicle is None:
            return EgoState()

        transform = self._vehicle.get_transform()
        velocity = self._vehicle.get_velocity()
        accel = self._vehicle.get_acceleration()
        control = self._vehicle.get_control()
        angular_vel = self._vehicle.get_angular_velocity()

        speed = math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)
        accel_mag = math.sqrt(accel.x ** 2 + accel.y ** 2 + accel.z ** 2)

        return EgoState(
            x=transform.location.x,
            y=transform.location.y,
            z=transform.location.z,
            yaw=math.radians(transform.rotation.yaw),
            pitch=math.radians(transform.rotation.pitch),
            roll=math.radians(transform.rotation.roll),
            speed=speed,
            acceleration=accel_mag,
            steering_angle=control.steer,
            velocity_x=velocity.x,
            velocity_y=velocity.y,
            angular_velocity_z=math.radians(angular_vel.z),
        )

    def apply_command(self, cmd: VehicleCommand) -> None:
        """
        Apply a VehicleCommand to the CARLA vehicle actuators.

        Args:
            cmd: Command from the control layer.
        """
        if self._vehicle is None:
            return

        control = carla.VehicleControl(
            throttle=max(0.0, min(1.0, cmd.throttle)),
            steer=max(-1.0, min(1.0, cmd.steer)),
            brake=max(0.0, min(1.0, cmd.brake)),
            hand_brake=cmd.hand_brake,
            reverse=cmd.reverse,
        )
        self._vehicle.apply_control(control)

    def update_spectator(self, world: Any) -> None:
        """
        Move the spectator (free-fly camera) to follow the ego vehicle.

        Creates a smooth third-person chase camera effect.
        """
        if self._vehicle is None:
            return

        transform = self._vehicle.get_transform()
        dx, dy, dz = self._cfg.spectator_offset

        # Compute position behind the vehicle based on its heading
        yaw = math.radians(transform.rotation.yaw)
        spec_x = transform.location.x + dx * math.cos(yaw) - dy * math.sin(yaw)
        spec_y = transform.location.y + dx * math.sin(yaw) + dy * math.cos(yaw)
        spec_z = transform.location.z + dz

        spectator = world.get_spectator()
        spectator.set_transform(carla.Transform(
            carla.Location(x=spec_x, y=spec_y, z=spec_z),
            carla.Rotation(pitch=self._cfg.spectator_pitch, yaw=transform.rotation.yaw),
        ))

    def get_speed_kmh(self) -> float:
        """Get current speed in km/h."""
        state = self.get_state()
        return state.speed * 3.6

    def get_bounding_box(self) -> Optional[Tuple[float, float, float]]:
        """Get vehicle bounding box dimensions (length, width, height) in meters."""
        if self._vehicle is None:
            return None
        bb = self._vehicle.bounding_box
        return (bb.extent.x * 2, bb.extent.y * 2, bb.extent.z * 2)

    def get_physics(self) -> Optional[dict]:
        """Get vehicle physics properties."""
        if self._vehicle is None:
            return None
        physics = self._vehicle.get_physics_control()
        return {
            "mass": physics.mass,
            "max_rpm": physics.max_rpm,
            "drag_coefficient": physics.drag_coefficient,
            "num_gears": len(physics.forward_gears) if hasattr(physics, "forward_gears") else 0,
        }

    @property
    def actor(self) -> Any:
        """The underlying CARLA vehicle actor."""
        return self._vehicle

    @property
    def spawn_transform(self) -> Any:
        """The transform where the vehicle was spawned."""
        return self._spawn_transform

    @property
    def is_alive(self) -> bool:
        return self._vehicle is not None and self._vehicle.is_alive

    def teleport(self, x: float, y: float, z: float, yaw: float = 0.0) -> None:
        """Teleport the vehicle to a specific world position."""
        if self._vehicle is None:
            return
        self._vehicle.set_transform(carla.Transform(
            carla.Location(x=x, y=y, z=z),
            carla.Rotation(yaw=yaw),
        ))
        logger.info("ego_teleported", x=x, y=y, z=z)

    def destroy(self) -> None:
        """Remove the ego vehicle from the world."""
        if self._vehicle and self._vehicle.is_alive:
            self._vehicle.destroy()
            logger.info("ego_destroyed")
        self._vehicle = None

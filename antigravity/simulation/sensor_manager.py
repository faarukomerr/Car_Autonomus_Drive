"""
antigravity.simulation.sensor_manager — Multi-sensor spawning, data routing, and management.

Manages the full sensor suite of a CARLA ego vehicle:

    ┌─────────────────────────────────────────────────────────┐
    │  Sensor Suite                                           │
    │                                                         │
    │  📷 RGB Camera (front, rear, left, right)               │
    │  📷 Depth Camera (forward)                              │
    │  📷 Semantic Segmentation Camera                        │
    │  🔴 LiDAR (roof-mounted)                                │
    │  📡 Radar (forward-facing)                              │
    │  🔔 Collision Sensor (event-based)                      │
    │  🚧 Lane Invasion Sensor (event-based)                  │
    │  📍 GNSS (GPS position)                                 │
    │  🧭 IMU (acceleration + gyroscope)                      │
    └─────────────────────────────────────────────────────────┘

Data flow:
    CARLA sensor → callback → numpy conversion → latest_data dict
                                              → registered callbacks
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import structlog

logger = structlog.get_logger(__name__)

try:
    import carla
except ImportError:
    carla = None  # type: ignore[assignment]


# ─── Sensor Definitions ──────────────────────────────────────────────────────


@dataclass
class SensorSpec:
    """Specification for a sensor to spawn."""
    name: str
    sensor_type: str                    # CARLA blueprint ID
    transform: Tuple[float, ...] = (0.0, 0.0, 2.4, 0.0, 0.0, 0.0)  # x, y, z, pitch, yaw, roll
    attributes: Dict[str, str] = field(default_factory=dict)


# Pre-defined sensor configurations
DEFAULT_SENSORS: List[SensorSpec] = [
    SensorSpec(
        name="front_camera",
        sensor_type="sensor.camera.rgb",
        transform=(1.5, 0.0, 2.4, -15.0, 0.0, 0.0),
        attributes={"image_size_x": "1280", "image_size_y": "720", "fov": "110"},
    ),
    SensorSpec(
        name="rear_camera",
        sensor_type="sensor.camera.rgb",
        transform=(-2.0, 0.0, 2.0, -10.0, 180.0, 0.0),
        attributes={"image_size_x": "640", "image_size_y": "480", "fov": "110"},
    ),
    SensorSpec(
        name="depth_camera",
        sensor_type="sensor.camera.depth",
        transform=(1.5, 0.0, 2.4, -15.0, 0.0, 0.0),
        attributes={"image_size_x": "1280", "image_size_y": "720", "fov": "110"},
    ),
    SensorSpec(
        name="semantic_camera",
        sensor_type="sensor.camera.semantic_segmentation",
        transform=(1.5, 0.0, 2.4, -15.0, 0.0, 0.0),
        attributes={"image_size_x": "1280", "image_size_y": "720", "fov": "110"},
    ),
    SensorSpec(
        name="lidar",
        sensor_type="sensor.lidar.ray_cast",
        transform=(0.0, 0.0, 2.5, 0.0, 0.0, 0.0),
        attributes={
            "channels": "64",
            "range": "100.0",
            "points_per_second": "300000",
            "rotation_frequency": "20",
            "upper_fov": "15",
            "lower_fov": "-25",
        },
    ),
    SensorSpec(
        name="radar",
        sensor_type="sensor.other.radar",
        transform=(2.0, 0.0, 1.0, 5.0, 0.0, 0.0),
        attributes={
            "horizontal_fov": "30",
            "vertical_fov": "10",
            "range": "100",
            "points_per_second": "1500",
        },
    ),
    SensorSpec(
        name="collision",
        sensor_type="sensor.other.collision",
        transform=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        attributes={},
    ),
    SensorSpec(
        name="lane_invasion",
        sensor_type="sensor.other.lane_invasion",
        transform=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        attributes={},
    ),
    SensorSpec(
        name="gnss",
        sensor_type="sensor.other.gnss",
        transform=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        attributes={"noise_alt_stddev": "0.01", "noise_lat_stddev": "0.00001"},
    ),
    SensorSpec(
        name="imu",
        sensor_type="sensor.other.imu",
        transform=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        attributes={},
    ),
]

# For lightweight runs (only the essentials for perception)
MINIMAL_SENSORS: List[SensorSpec] = [
    DEFAULT_SENSORS[0],   # front_camera
    DEFAULT_SENSORS[6],   # collision
    DEFAULT_SENSORS[7],   # lane_invasion
]


# ─── Sensor Manager ──────────────────────────────────────────────────────────


class SensorManager:
    """
    Manages the lifecycle and data flow of all sensors on the ego vehicle.

    Usage:
        manager = SensorManager()
        manager.setup(world, vehicle)                # spawn default suite
        manager.setup(world, vehicle, MINIMAL_SENSORS)  # or minimal set

        frame = manager.get_latest("front_camera")   # numpy BGR array
        manager.register_callback("front_camera", my_callback)

        manager.destroy_all()
    """

    def __init__(self) -> None:
        self._sensors: Dict[str, Any] = {}         # name → CARLA actor
        self._callbacks: Dict[str, List[Callable]] = {}
        self._latest_data: Dict[str, Any] = {}
        self._event_log: List[Dict[str, Any]] = []  # collision / lane invasion events
        self._frame_counts: Dict[str, int] = {}

    def setup(
        self,
        world: Any,
        vehicle: Any,
        specs: Optional[List[SensorSpec]] = None,
    ) -> None:
        """
        Spawn all sensors from a list of SensorSpecs and attach to the vehicle.

        Args:
            world: CARLA world object.
            vehicle: CARLA vehicle actor to attach sensors to.
            specs: List of SensorSpec. Defaults to DEFAULT_SENSORS.
        """
        sensor_specs = specs if specs is not None else DEFAULT_SENSORS

        for spec in sensor_specs:
            self._spawn_sensor(world, vehicle, spec)

        logger.info("sensor_suite_ready",
                     count=len(self._sensors),
                     names=list(self._sensors.keys()))

    def _spawn_sensor(self, world: Any, vehicle: Any, spec: SensorSpec) -> None:
        """Spawn a single sensor and register its data handler."""
        bp_lib = world.get_blueprint_library()
        bp = bp_lib.find(spec.sensor_type)

        for attr_name, attr_val in spec.attributes.items():
            if bp.has_attribute(attr_name):
                bp.set_attribute(attr_name, attr_val)

        # Build transform from the spec
        x, y, z = spec.transform[0], spec.transform[1], spec.transform[2]
        pitch = spec.transform[3] if len(spec.transform) > 3 else 0.0
        yaw = spec.transform[4] if len(spec.transform) > 4 else 0.0
        roll = spec.transform[5] if len(spec.transform) > 5 else 0.0

        transform = carla.Transform(
            carla.Location(x=x, y=y, z=z),
            carla.Rotation(pitch=pitch, yaw=yaw, roll=roll),
        )

        sensor = world.spawn_actor(bp, transform, attach_to=vehicle)
        sensor.listen(lambda data, name=spec.name: self._on_data(name, data))

        self._sensors[spec.name] = sensor
        self._frame_counts[spec.name] = 0
        logger.debug("sensor_spawned", name=spec.name, type=spec.sensor_type)

    # ── Spawn Convenience Methods (single sensors) ────────────────────────

    def spawn_camera(
        self,
        world: Any,
        vehicle: Any,
        name: str = "front_camera",
        width: int = 1280,
        height: int = 720,
        fov: int = 110,
        position: tuple = (1.5, 0.0, 2.4),
    ) -> None:
        """Spawn a single RGB camera (backward-compatible API)."""
        spec = SensorSpec(
            name=name,
            sensor_type="sensor.camera.rgb",
            transform=(*position, -15.0, 0.0, 0.0),
            attributes={
                "image_size_x": str(width),
                "image_size_y": str(height),
                "fov": str(fov),
            },
        )
        self._spawn_sensor(world, vehicle, spec)

    def spawn_lidar(
        self,
        world: Any,
        vehicle: Any,
        name: str = "lidar",
        channels: int = 64,
        range_m: float = 100.0,
        points_per_second: int = 300000,
        position: tuple = (0.0, 0.0, 2.5),
    ) -> None:
        """Spawn a single LiDAR sensor (backward-compatible API)."""
        spec = SensorSpec(
            name=name,
            sensor_type="sensor.lidar.ray_cast",
            transform=(*position, 0.0, 0.0, 0.0),
            attributes={
                "channels": str(channels),
                "range": str(range_m),
                "points_per_second": str(points_per_second),
            },
        )
        self._spawn_sensor(world, vehicle, spec)

    # ── Data Handling ─────────────────────────────────────────────────────

    def _on_data(self, name: str, data: Any) -> None:
        """Internal callback when a sensor produces data."""
        self._frame_counts[name] = self._frame_counts.get(name, 0) + 1
        processed = self._process_data(name, data)
        self._latest_data[name] = processed

        # Dispatch to registered callbacks
        for cb in self._callbacks.get(name, []):
            try:
                cb(processed)
            except Exception:
                logger.exception("sensor_callback_error", sensor=name)

    def _process_data(self, name: str, data: Any) -> Any:
        """Convert CARLA sensor data to numpy arrays or event records."""

        # RGB and Depth cameras → numpy array
        if hasattr(data, "raw_data") and hasattr(data, "height"):
            array = np.frombuffer(data.raw_data, dtype=np.uint8)
            array = array.reshape((data.height, data.width, 4))

            if "depth" in name:
                # Depth camera: convert BGRA to normalized depth
                depth = array[:, :, :3].astype(np.float32)
                depth = (depth[:, :, 2] + depth[:, :, 1] * 256.0 + depth[:, :, 0] * 65536.0)
                depth /= (256.0 * 256.0 * 256.0 - 1.0)
                depth *= 1000.0  # meters
                return depth
            elif "semantic" in name:
                # Semantic segmentation: red channel = class ID
                return array[:, :, 2].copy()  # class labels in R channel
            else:
                # RGB: BGRA → BGR
                return array[:, :, :3].copy()

        # LiDAR → (N, 4) point cloud [x, y, z, intensity]
        if "lidar" in name and hasattr(data, "raw_data"):
            points = np.frombuffer(data.raw_data, dtype=np.float32)
            return points.reshape((-1, 4)).copy()

        # Radar → list of detections
        if "radar" in name and hasattr(data, "__iter__"):
            detections = []
            for d in data:
                detections.append({
                    "velocity": d.velocity,
                    "azimuth": d.azimuth,
                    "altitude": d.altitude,
                    "depth": d.depth,
                })
            return detections

        # Collision → event log
        if "collision" in name:
            event = {
                "type": "collision",
                "frame": data.frame,
                "actor": data.other_actor.type_id if data.other_actor else "unknown",
                "intensity": data.normal_impulse.length() if hasattr(data.normal_impulse, "length") else 0,
            }
            self._event_log.append(event)
            logger.warning("collision_detected", **event)
            return event

        # Lane invasion → event log
        if "lane_invasion" in name:
            markings = [str(m.type) for m in data.crossed_lane_markings]
            event = {
                "type": "lane_invasion",
                "frame": data.frame,
                "markings": markings,
            }
            self._event_log.append(event)
            logger.warning("lane_invasion_detected", markings=markings)
            return event

        # GNSS → lat/lon/alt dict
        if "gnss" in name:
            return {"lat": data.latitude, "lon": data.longitude, "alt": data.altitude}

        # IMU → accelerometer + gyroscope dict
        if "imu" in name:
            return {
                "accelerometer": (data.accelerometer.x, data.accelerometer.y, data.accelerometer.z),
                "gyroscope": (data.gyroscope.x, data.gyroscope.y, data.gyroscope.z),
                "compass": data.compass,
            }

        return data

    # ── Public API ────────────────────────────────────────────────────────

    def register_callback(self, sensor_name: str, callback: Callable) -> None:
        """Register a callback for sensor data."""
        if sensor_name not in self._callbacks:
            self._callbacks[sensor_name] = []
        self._callbacks[sensor_name].append(callback)

    def get_latest(self, sensor_name: str) -> Optional[Any]:
        """Get the most recent processed data from a sensor."""
        return self._latest_data.get(sensor_name)

    def get_frame(self, sensor_name: str) -> Optional[np.ndarray]:
        """Get the latest camera frame as a numpy BGR array (convenience)."""
        data = self._latest_data.get(sensor_name)
        if isinstance(data, np.ndarray) and data.ndim == 3:
            return data
        return None

    @property
    def event_log(self) -> List[Dict[str, Any]]:
        """All collision and lane invasion events."""
        return list(self._event_log)

    @property
    def collision_count(self) -> int:
        return sum(1 for e in self._event_log if e.get("type") == "collision")

    @property
    def lane_invasion_count(self) -> int:
        return sum(1 for e in self._event_log if e.get("type") == "lane_invasion")

    @property
    def sensor_names(self) -> List[str]:
        return list(self._sensors.keys())

    def get_frame_count(self, sensor_name: str) -> int:
        return self._frame_counts.get(sensor_name, 0)

    # ── Cleanup ───────────────────────────────────────────────────────────

    def destroy_all(self) -> None:
        """Stop and destroy all spawned sensors."""
        for name, sensor in self._sensors.items():
            try:
                if sensor.is_alive:
                    sensor.stop()
                    sensor.destroy()
                logger.debug("sensor_destroyed", name=name)
            except Exception:
                logger.exception("sensor_destroy_error", name=name)

        self._sensors.clear()
        self._latest_data.clear()
        self._frame_counts.clear()
        logger.info("all_sensors_destroyed")

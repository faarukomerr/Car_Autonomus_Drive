"""
antigravity.common.data_classes — Core data models shared across the system.

All inter-module communication uses these typed data classes to enforce
interface contracts and enable static analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional

import numpy as np


# ─── Enums ────────────────────────────────────────────────────────────────────


class ObjectClass(Enum):
    """Detectable object categories."""
    VEHICLE = auto()
    PEDESTRIAN = auto()
    CYCLIST = auto()
    TRAFFIC_SIGN = auto()
    TRAFFIC_LIGHT = auto()
    UNKNOWN = auto()


class SignType(Enum):
    """Traffic sign classifications (subset of GTSRB)."""
    SPEED_30 = 0
    SPEED_50 = 1
    SPEED_60 = 2
    SPEED_70 = 3
    SPEED_80 = 4
    STOP = 14
    YIELD = 13
    NO_ENTRY = 17
    PRIORITY = 12
    UNKNOWN = -1


class DrivingState(Enum):
    """Behavioral planner FSM states."""
    LANE_FOLLOW = auto()
    LANE_CHANGE_LEFT = auto()
    LANE_CHANGE_RIGHT = auto()
    STOP = auto()
    EMERGENCY_BRAKE = auto()
    JUNCTION_HANDLING = auto()
    TRAFFIC_JAM = auto()


# ─── Data Classes ─────────────────────────────────────────────────────────────


@dataclass
class BoundingBox:
    """2D bounding box in pixel coordinates."""
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2)

    @property
    def area(self) -> float:
        return (self.x_max - self.x_min) * (self.y_max - self.y_min)


@dataclass
class DetectedObject:
    """A single detected object from the perception pipeline."""
    object_class: ObjectClass
    bbox: BoundingBox
    confidence: float
    distance: float                     # estimated distance in meters
    tracking_id: Optional[int] = None   # assigned by tracker
    relative_velocity: float = 0.0      # m/s, negative = approaching
    sign_type: Optional[SignType] = None
    lateral_distance: float = 0.0       # meters, lateral diff from ego y


@dataclass
class LaneInfo:
    """Lane detection output — polynomial coefficients for left/right lanes."""
    left_coefficients: Optional[np.ndarray] = None   # 2nd-order poly [a, b, c]
    right_coefficients: Optional[np.ndarray] = None
    center_offset: float = 0.0                        # meters from lane center (+ = right)
    curvature: float = 0.0                            # 1/radius in meters
    lane_width: float = 3.5                           # estimated lane width
    detected: bool = False


@dataclass
class EgoState:
    """Current state of the ego vehicle."""
    x: float = 0.0               # world X position (meters)
    y: float = 0.0               # world Y position
    z: float = 0.0               # world Z position
    yaw: float = 0.0             # heading in radians
    pitch: float = 0.0
    roll: float = 0.0
    speed: float = 0.0           # m/s
    acceleration: float = 0.0   # m/s²
    steering_angle: float = 0.0  # radians


@dataclass
class WorldSnapshot:
    """
    Unified world state produced by sensor fusion.
    This is the primary input to the planning layer.
    """
    timestamp: float                              # simulation time in seconds
    ego: EgoState
    lanes: LaneInfo = field(default_factory=LaneInfo)
    objects: List[DetectedObject] = field(default_factory=list)
    speed_limit: float = 50.0                    # km/h, from sign recognition
    traffic_light_state: Optional[str] = None    # "RED" | "GREEN" | "YELLOW" | None


@dataclass
class TrajectoryPoint:
    """A single point on a planned trajectory."""
    x: float
    y: float
    target_speed: float   # m/s
    heading: float        # radians
    curvature: float = 0.0


@dataclass
class VehicleCommand:
    """Command sent to the vehicle actuators."""
    throttle: float = 0.0    # [0.0, 1.0]
    steer: float = 0.0       # [-1.0, 1.0]  negative = left
    brake: float = 0.0       # [0.0, 1.0]
    hand_brake: bool = False
    reverse: bool = False

"""
antigravity.perception.fusion — Sensor fusion building a unified WorldSnapshot.

Merges outputs from all perception modules into a single, timestamped
world model that the planning layer consumes.
"""

from __future__ import annotations

import time
from typing import List

import structlog

from antigravity.common.data_classes import (
    DetectedObject,
    EgoState,
    LaneInfo,
    WorldSnapshot,
)

logger = structlog.get_logger(__name__)


class SensorFusion:
    """
    Fuses perception outputs into a WorldSnapshot.

    Call update_*() from each perception module, then call build_snapshot()
    to produce the fused world model for the current tick.
    """

    def __init__(self) -> None:
        self._ego_state: EgoState = EgoState()
        self._lane_info: LaneInfo = LaneInfo()
        self._objects: List[DetectedObject] = []
        self._speed_limit: float = 50.0
        self._traffic_light: str | None = None

    def update_ego(self, state: EgoState) -> None:
        """Update the ego vehicle state."""
        self._ego_state = state

    def update_lanes(self, lanes: LaneInfo) -> None:
        """Update lane detection results."""
        self._lane_info = lanes

    def update_objects(self, objects: List[DetectedObject]) -> None:
        """Add detected objects (pedestrians, vehicles, etc.)."""
        self._objects.extend(objects)

    def update_speed_limit(self, limit_kmh: float) -> None:
        """Update the current speed limit from sign recognition."""
        self._speed_limit = limit_kmh

    def update_traffic_light(self, state: str | None) -> None:
        """Update traffic light state."""
        self._traffic_light = state

    def build_snapshot(self) -> WorldSnapshot:
        """Build and return the fused world snapshot, then reset for next tick."""
        snapshot = WorldSnapshot(
            timestamp=time.time(),
            ego=self._ego_state,
            lanes=self._lane_info,
            objects=list(self._objects),
            speed_limit=self._speed_limit,
            traffic_light_state=self._traffic_light,
        )

        # Reset per-tick data
        self._objects.clear()

        logger.debug(
            "world_snapshot",
            num_objects=len(snapshot.objects),
            lanes_detected=snapshot.lanes.detected,
            speed=round(snapshot.ego.speed, 2),
        )

        return snapshot

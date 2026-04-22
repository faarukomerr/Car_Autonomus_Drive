"""Shared test fixtures."""

import pytest

from antigravity.common.data_classes import (
    BoundingBox,
    DetectedObject,
    EgoState,
    LaneInfo,
    ObjectClass,
    WorldSnapshot,
)


@pytest.fixture
def ego_state() -> EgoState:
    """A default ego state moving at ~50 km/h."""
    return EgoState(x=100.0, y=200.0, z=0.0, yaw=0.0, speed=13.89)  # ~50 km/h


@pytest.fixture
def empty_snapshot(ego_state: EgoState) -> WorldSnapshot:
    """A WorldSnapshot with no objects."""
    return WorldSnapshot(timestamp=0.0, ego=ego_state)


@pytest.fixture
def snapshot_with_vehicle(ego_state: EgoState) -> WorldSnapshot:
    """A WorldSnapshot with one vehicle ahead."""
    vehicle = DetectedObject(
        object_class=ObjectClass.VEHICLE,
        bbox=BoundingBox(100, 200, 300, 400),
        confidence=0.9,
        distance=20.0,
    )
    return WorldSnapshot(
        timestamp=0.0,
        ego=ego_state,
        objects=[vehicle],
        lanes=LaneInfo(detected=True, center_offset=0.1),
    )

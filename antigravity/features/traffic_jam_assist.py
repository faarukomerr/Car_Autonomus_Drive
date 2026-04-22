"""
antigravity.features.traffic_jam_assist — Low-speed autonomous driving in congested traffic.

Implements adaptive cruise control with lane centering and stop-and-go capability
for speeds below 60 km/h.
"""

from __future__ import annotations

import structlog

from antigravity.common.constants import KMH_TO_MS, TJA_MAX_SPEED_KMH, TJA_MIN_GAP, TJA_STOP_THRESHOLD
from antigravity.common.data_classes import (
    DetectedObject,
    ObjectClass,
    VehicleCommand,
    WorldSnapshot,
)
from antigravity.control.longitudinal import LongitudinalController
from antigravity.control.vehicle_command import VehicleCommandBuilder

logger = structlog.get_logger(__name__)


class TrafficJamAssist:
    """
    Traffic Jam Assist (TJA) — stop-and-go driving in congested traffic.

    Operational domain:
    - Speed < 60 km/h
    - Lead vehicle detected ahead
    """

    def __init__(
        self,
        max_speed_kmh: float = TJA_MAX_SPEED_KMH,
        min_gap: float = TJA_MIN_GAP,
        stop_threshold: float = TJA_STOP_THRESHOLD,
    ) -> None:
        self._max_speed = max_speed_kmh * KMH_TO_MS
        self._min_gap = min_gap
        self._stop_threshold = stop_threshold
        self._active: bool = False
        self._long_ctrl = LongitudinalController(kp=0.8, ki=0.05, kd=0.03)

    @property
    def is_active(self) -> bool:
        return self._active

    def activate(self) -> None:
        self._active = True
        self._long_ctrl.reset()
        logger.info("tja_activated")

    def deactivate(self) -> None:
        self._active = False
        logger.info("tja_deactivated")

    def step(self, snapshot: WorldSnapshot, dt: float = 0.05) -> VehicleCommand:
        """
        Execute one TJA step.

        Adapts speed to maintain a safe following distance to the lead vehicle.
        """
        if not self._active:
            return VehicleCommand()

        lead = self._find_lead_vehicle(snapshot)

        if lead is None:
            # No lead vehicle — cruise at max TJA speed
            target_speed = self._max_speed
        elif lead.distance < self._min_gap:
            # Too close — stop
            target_speed = 0.0
        else:
            # Adaptive speed based on gap
            gap_ratio = min(lead.distance / (self._min_gap * 3), 1.0)
            target_speed = self._max_speed * gap_ratio

        # Cap to speed limit
        target_speed = min(target_speed, snapshot.speed_limit * KMH_TO_MS, self._max_speed)

        throttle, brake = self._long_ctrl.compute(target_speed, snapshot.ego.speed, dt)

        # Steering: basic lane centering from lane offset
        steer = -snapshot.lanes.center_offset * 0.5 if snapshot.lanes.detected else 0.0

        return VehicleCommandBuilder.build(throttle=throttle, steer=steer, brake=brake)

    @staticmethod
    def _find_lead_vehicle(snapshot: WorldSnapshot) -> DetectedObject | None:
        """Find the closest vehicle directly ahead."""
        vehicles = [
            obj for obj in snapshot.objects
            if obj.object_class == ObjectClass.VEHICLE and obj.distance > 0
        ]
        if not vehicles:
            return None
        return min(vehicles, key=lambda v: v.distance)

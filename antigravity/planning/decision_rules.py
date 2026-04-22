"""
antigravity.planning.decision_rules — Concrete decision rules for the ADAS system.

Rules are ordered by priority (higher = checked first):

    Priority 100: EmergencyBrakeRule     — Imminent collision avoidance
    Priority  90: PedestrianBrakeRule    — Pedestrian in close proximity
    Priority  80: RedLightStopRule       — Red traffic light / stop sign
    Priority  70: SpeedSignRule          — Adjust to detected speed limit
    Priority  60: TrafficJamRule         — Low-speed congested traffic
    Priority  50: LaneCorrectionRule     — Steer back toward lane center
    Priority  40: CurveSpeedRule         — Slow down for sharp curves
    Priority  30: SafeFollowRule         — Maintain safe following distance
    Priority  10: LaneFollowRule         — Default cruising behavior

Each rule is a standalone class — add new ones by subclassing DecisionRule.
"""

from __future__ import annotations

from antigravity.common.constants import EMERGENCY_BRAKE_TTC, KMH_TO_MS, TJA_MAX_SPEED_KMH
from antigravity.common.data_classes import (
    DetectedObject,
    DrivingState,
    ObjectClass,
    SignType,
    WorldSnapshot,
)
from antigravity.planning.decision_engine import ActionType, Decision, DecisionRule


# ─── Helper ──────────────────────────────────────────────────────────────────


def _closest_of_class(snapshot: WorldSnapshot, *classes: ObjectClass, in_lane_only: bool = True) -> DetectedObject | None:
    """Find the nearest object of the given class(es)."""
    candidates = []
    for o in snapshot.objects:
        if o.object_class in classes and o.distance > 0:
            if in_lane_only and o.object_class == ObjectClass.VEHICLE:
                if abs(o.lateral_distance) < 1.8:
                    candidates.append(o)
            else:
                candidates.append(o)
    return min(candidates, key=lambda o: o.distance) if candidates else None


def _time_to_collision(distance: float, speed: float) -> float:
    """Compute time-to-collision. Returns float('inf') if speed is near zero."""
    if speed < 0.1:
        return float("inf")
    return distance / speed


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PRIORITY 100 — Emergency Brake
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class EmergencyBrakeRule(DecisionRule):
    """
    HIGHEST PRIORITY — Triggers full braking when time-to-collision
    with ANY obstacle is critically low.

    Condition: TTC < EMERGENCY_BRAKE_TTC (default 1.5s)
    """

    name = "emergency_brake"
    priority = 100

    def __init__(self, ttc_threshold: float = EMERGENCY_BRAKE_TTC) -> None:
        self._ttc_threshold = ttc_threshold

    def evaluate(self, snapshot: WorldSnapshot) -> bool:
        closest = _closest_of_class(snapshot, ObjectClass.VEHICLE, ObjectClass.PEDESTRIAN)
        if closest is None:
            return False
        ttc = _time_to_collision(closest.distance, snapshot.ego.speed)
        return ttc < self._ttc_threshold

    def decide(self, snapshot: WorldSnapshot) -> Decision:
        closest = _closest_of_class(snapshot, ObjectClass.VEHICLE, ObjectClass.PEDESTRIAN)
        dist = closest.distance if closest else 0
        ttc = _time_to_collision(dist, snapshot.ego.speed) if closest else 0
        return Decision(
            state=DrivingState.EMERGENCY_BRAKE,
            target_speed=0.0,
            brake_force=1.0,
            actions=[ActionType.EMERGENCY_BRAKE],
            confidence=1.0,
            reason=f"TTC={ttc:.1f}s < {self._ttc_threshold}s, obstacle at {dist:.1f}m",
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PRIORITY 90 — Pedestrian Proximity Brake
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class PedestrianBrakeRule(DecisionRule):
    """
    Brake for pedestrians within a danger zone, even if TTC is not critical.

    This fires at a longer distance than the emergency brake because
    pedestrians are unpredictable — early deceleration is safer.

    Condition: Pedestrian < danger_distance (default 15m)
    """

    name = "pedestrian_brake"
    priority = 90

    def __init__(self, danger_distance: float = 15.0) -> None:
        self._danger_distance = danger_distance

    def evaluate(self, snapshot: WorldSnapshot) -> bool:
        ped = _closest_of_class(snapshot, ObjectClass.PEDESTRIAN)
        return ped is not None and ped.distance < self._danger_distance

    def decide(self, snapshot: WorldSnapshot) -> Decision:
        ped = _closest_of_class(snapshot, ObjectClass.PEDESTRIAN)
        dist = ped.distance if ped else self._danger_distance

        # Proportional braking — harder when closer
        brake_ratio = 1.0 - (dist / self._danger_distance)
        brake_force = min(1.0, max(0.3, brake_ratio))

        # Target speed proportional to distance
        target_speed = max(0.0, (dist / self._danger_distance) * 5.0 * KMH_TO_MS)

        action = ActionType.BRAKE if dist > 5 else ActionType.EMERGENCY_BRAKE

        return Decision(
            state=DrivingState.STOP if dist < 5 else DrivingState.LANE_FOLLOW,
            target_speed=target_speed,
            brake_force=brake_force,
            actions=[action],
            confidence=ped.confidence if ped else 0.5,
            reason=f"Pedestrian at {dist:.1f}m, braking at {brake_force:.0%}",
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PRIORITY 80 — Red Light / Stop Sign
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class RedLightStopRule(DecisionRule):
    """
    Stop for red traffic lights and detected stop signs.

    Condition: traffic_light_state == "RED" OR stop sign detected nearby
    """

    name = "red_light_stop"
    priority = 80

    def __init__(self, stop_sign_distance: float = 25.0) -> None:
        self._stop_sign_distance = stop_sign_distance

    def evaluate(self, snapshot: WorldSnapshot) -> bool:
        if snapshot.traffic_light_state == "RED":
            return True
        # Check for stop signs within range
        for obj in snapshot.objects:
            if (obj.object_class == ObjectClass.TRAFFIC_SIGN
                    and obj.sign_type == SignType.STOP
                    and obj.distance < self._stop_sign_distance):
                return True
        return False

    def decide(self, snapshot: WorldSnapshot) -> Decision:
        if snapshot.traffic_light_state == "RED":
            reason = "Red traffic light detected"
        else:
            reason = "Stop sign detected"

        return Decision(
            state=DrivingState.STOP,
            target_speed=0.0,
            brake_force=0.6,
            actions=[ActionType.STOP],
            confidence=1.0,
            reason=reason,
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PRIORITY 70 — Speed Sign Compliance
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class SpeedSignRule(DecisionRule):
    """
    Adjust speed when a speed limit sign is detected.

    Only fires when the current speed exceeds the detected limit.

    Condition: speed_limit detected AND ego speed > limit + margin
    """

    name = "speed_sign"
    priority = 70

    def __init__(self, margin_kmh: float = 3.0) -> None:
        self._margin = margin_kmh

    def evaluate(self, snapshot: WorldSnapshot) -> bool:
        current_kmh = snapshot.ego.speed * 3.6
        return current_kmh > snapshot.speed_limit + self._margin

    def decide(self, snapshot: WorldSnapshot) -> Decision:
        limit_ms = snapshot.speed_limit * KMH_TO_MS
        current_kmh = snapshot.ego.speed * 3.6

        return Decision(
            state=DrivingState.LANE_FOLLOW,
            target_speed=limit_ms,
            actions=[ActionType.DECELERATE, ActionType.SET_SPEED],
            confidence=0.9,
            reason=f"Speed {current_kmh:.0f} km/h > limit {snapshot.speed_limit:.0f} km/h, decelerating",
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PRIORITY 65 — Lane Change logic
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class LaneChangeRule(DecisionRule):
    """
    Attempt to change lanes if there is a slow vehicle ahead and an adjacent lane is clear.
    """
    name = "lane_change"
    priority = 65

    def __init__(self, check_distance: float = 25.0, lane_width: float = 3.5) -> None:
        self._check_distance = check_distance
        self._lane_width = lane_width
        self._target_lane_offset = 0.0
        self._is_changing_lane = False
        self._change_dir = "LEFT"

    def evaluate(self, snapshot: WorldSnapshot) -> bool:
        # Are we currently changing lanes?
        if self._is_changing_lane:
            # Check if we've reached the target lane
            if abs(snapshot.ego.y - self._target_lane_offset) < 0.2:
                self._is_changing_lane = False
                return False
            return True

        # Check for vehicle ahead in our lane
        ego_y = snapshot.ego.y
        ahead_vehicle = _closest_of_class(snapshot, ObjectClass.VEHICLE)
        
        # Only consider a lane change if we are approaching a slower vehicle and traffic is jamming
        if not ahead_vehicle or ahead_vehicle.distance > self._check_distance:
            return False
            
        # Can we change left? (-y)
        left_lane_y = ego_y - self._lane_width
        if left_lane_y >= -4.0: # Keep within bounds (max 3 lanes: -3.5, 0, 3.5)
            left_clear = not any(
                o.object_class == ObjectClass.VEHICLE and abs((float(o.lateral_distance) + ego_y) - left_lane_y) < 1.0 and abs(o.distance) < self._check_distance
                for o in snapshot.objects
            )
            if left_clear:
                self._is_changing_lane = True
                self._target_lane_offset = left_lane_y
                self._change_dir = "LEFT"
                return True

        # Can we change right? (+y)
        right_lane_y = ego_y + self._lane_width
        if right_lane_y <= 4.0:
            right_clear = not any(
                o.object_class == ObjectClass.VEHICLE and abs((float(o.lateral_distance) + ego_y) - right_lane_y) < 1.0 and abs(o.distance) < self._check_distance
                for o in snapshot.objects
            )
            if right_clear:
                self._is_changing_lane = True
                self._target_lane_offset = right_lane_y
                self._change_dir = "RIGHT"
                return True

        return False

    def decide(self, snapshot: WorldSnapshot) -> Decision:
        # P-D steering control: correct both lateral offset and heading (yaw)
        offset_error = snapshot.ego.y - self._target_lane_offset
        
        # steer: negative to go -y, positive to go +y
        # we also need to counteract the current yaw so the car straightens out
        steer = -offset_error * 0.5 - snapshot.ego.yaw * 1.5
        steer = max(-1.0, min(1.0, steer))

        state = DrivingState.LANE_CHANGE_LEFT if self._change_dir == "LEFT" else DrivingState.LANE_CHANGE_RIGHT
        
        return Decision(
            state=state,
            target_speed=snapshot.speed_limit * KMH_TO_MS,
            steer_correction=steer,
            actions=[ActionType.STEER_LEFT] if self._change_dir == "LEFT" else [ActionType.STEER_RIGHT],
            confidence=0.9,
            reason=f"Lane change {self._change_dir} to overtake slow vehicle."
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PRIORITY 60 — Traffic Jam Assist
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TrafficJamRule(DecisionRule):
    """
    Engage traffic jam mode when congestion is detected.

    Condition: Vehicle ahead < 15m AND ego speed < 30 km/h
    """

    name = "traffic_jam"
    priority = 60

    def __init__(self, max_distance: float = 15.0, max_speed_kmh: float = 30.0) -> None:
        self._max_distance = max_distance
        self._max_speed_kmh = max_speed_kmh

    def evaluate(self, snapshot: WorldSnapshot) -> bool:
        closest_vehicle = _closest_of_class(snapshot, ObjectClass.VEHICLE)
        if closest_vehicle is None:
            return False
        speed_kmh = snapshot.ego.speed * 3.6
        return speed_kmh < self._max_speed_kmh and closest_vehicle.distance < self._max_distance

    def decide(self, snapshot: WorldSnapshot) -> Decision:
        closest = _closest_of_class(snapshot, ObjectClass.VEHICLE)
        dist = closest.distance if closest else self._max_distance

        target = min(snapshot.speed_limit * KMH_TO_MS, TJA_MAX_SPEED_KMH * KMH_TO_MS)

        # Adaptive gap: speed up if vehicle ahead is pulling away, slow if closing
        if closest and closest.relative_velocity > 0.5:
            target = min(target, closest.relative_velocity + snapshot.ego.speed)

        return Decision(
            state=DrivingState.TRAFFIC_JAM,
            target_speed=max(0.0, target),
            actions=[ActionType.DECELERATE],
            confidence=0.85,
            reason=f"Traffic jam — vehicle at {dist:.1f}m, limiting to {target*3.6:.0f} km/h",
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PRIORITY 50 — Lane Deviation Correction
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class LaneCorrectionRule(DecisionRule):
    """
    Apply steering correction when the vehicle drifts from lane center.

    Condition: |center_offset| > threshold (default 0.3m)
    """

    name = "lane_correction"
    priority = 50

    def __init__(self, offset_threshold: float = 0.3, gain: float = 2.0) -> None:
        self._threshold = offset_threshold
        self._gain = gain

    def evaluate(self, snapshot: WorldSnapshot) -> bool:
        if not snapshot.lanes.detected:
            return False
        return abs(snapshot.lanes.center_offset) > self._threshold

    def decide(self, snapshot: WorldSnapshot) -> Decision:
        offset = snapshot.lanes.center_offset

        # Proportional-Derivative correction (offset + yaw damping)
        correction = -offset * self._gain - snapshot.ego.yaw * 1.0
        correction = max(-1.0, min(1.0, correction))

        direction = ActionType.STEER_LEFT if correction < 0 else ActionType.STEER_RIGHT

        return Decision(
            state=DrivingState.LANE_FOLLOW,
            target_speed=snapshot.speed_limit * KMH_TO_MS,
            steer_correction=correction,
            actions=[direction],
            confidence=0.8,
            reason=f"Lane offset {offset:+.2f}m, steering correction {correction:+.2f}",
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PRIORITY 40 — Curve Speed Adaptation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class CurveSpeedRule(DecisionRule):
    """
    Reduce speed for sharp curves detected from lane curvature.

    Condition: curvature > threshold
    """

    name = "curve_speed"
    priority = 40

    def __init__(self, curvature_threshold: float = 0.005, min_speed_kmh: float = 20.0) -> None:
        self._curvature_threshold = curvature_threshold
        self._min_speed_kmh = min_speed_kmh

    def evaluate(self, snapshot: WorldSnapshot) -> bool:
        return snapshot.lanes.detected and snapshot.lanes.curvature > self._curvature_threshold

    def decide(self, snapshot: WorldSnapshot) -> Decision:
        curvature = snapshot.lanes.curvature

        # Higher curvature → lower target speed
        speed_factor = max(0.3, 1.0 - (curvature / 0.02))
        target = max(self._min_speed_kmh * KMH_TO_MS, snapshot.speed_limit * KMH_TO_MS * speed_factor)

        return Decision(
            state=DrivingState.LANE_FOLLOW,
            target_speed=target,
            actions=[ActionType.DECELERATE],
            confidence=0.75,
            reason=f"Curve detected (κ={curvature:.4f}), target {target*3.6:.0f} km/h",
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PRIORITY 30 — Safe Following Distance
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class SafeFollowRule(DecisionRule):
    """
    Maintain safe following distance from the vehicle ahead.

    Uses the 2-second rule: safe distance = speed × 2.0 seconds.

    Condition: Vehicle ahead AND distance < safe_distance
    """

    name = "safe_follow"
    priority = 30

    def __init__(self, time_gap: float = 2.0) -> None:
        self._time_gap = time_gap

    def evaluate(self, snapshot: WorldSnapshot) -> bool:
        closest = _closest_of_class(snapshot, ObjectClass.VEHICLE)
        if closest is None:
            return False
        safe_distance = max(5.0, snapshot.ego.speed * self._time_gap)
        return closest.distance < safe_distance

    def decide(self, snapshot: WorldSnapshot) -> Decision:
        closest = _closest_of_class(snapshot, ObjectClass.VEHICLE)
        dist = closest.distance if closest else 50

        safe_distance = max(5.0, snapshot.ego.speed * self._time_gap)
        ratio = dist / safe_distance  # 0 = touching, 1 = at safe boundary

        # Match speed of vehicle ahead, scaled by how close we are
        target = snapshot.ego.speed * max(0.3, ratio)

        return Decision(
            state=DrivingState.LANE_FOLLOW,
            target_speed=target,
            actions=[ActionType.DECELERATE],
            confidence=0.8,
            reason=f"Vehicle at {dist:.1f}m < safe {safe_distance:.1f}m, targeting {target*3.6:.0f} km/h",
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PRIORITY 10 — Default Lane Follow
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class LaneFollowRule(DecisionRule):
    """
    Default behavior — cruise at the speed limit in the current lane.

    This always evaluates to True and serves as the catch-all fallback.
    """

    name = "lane_follow"
    priority = 10

    def evaluate(self, snapshot: WorldSnapshot) -> bool:
        return True  # always matches

    def decide(self, snapshot: WorldSnapshot) -> Decision:
        target = snapshot.speed_limit * KMH_TO_MS

        return Decision(
            state=DrivingState.LANE_FOLLOW,
            target_speed=target,
            actions=[ActionType.MAINTAIN],
            confidence=1.0,
            reason=f"Cruising at {snapshot.speed_limit:.0f} km/h",
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Factory
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


ALL_RULES = [
    EmergencyBrakeRule,
    PedestrianBrakeRule,
    RedLightStopRule,
    SpeedSignRule,
    LaneChangeRule,
    TrafficJamRule,
    LaneCorrectionRule,
    CurveSpeedRule,
    SafeFollowRule,
    LaneFollowRule,
]


def create_default_rules() -> list[DecisionRule]:
    """Create instances of all default rules with standard parameters."""
    return [RuleCls() for RuleCls in ALL_RULES]

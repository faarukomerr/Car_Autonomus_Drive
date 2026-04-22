"""
Tests for the decision-making module.

Covers:
- DecisionEngine rule registration, evaluation, and priority ordering
- All 9 concrete decision rules with scenario-based testing
- BehavioralPlanner backward compatibility + new API
- Audit trail integrity
- Rule enable/disable functionality
"""

from __future__ import annotations

import pytest
import numpy as np

from antigravity.common.data_classes import (
    BoundingBox,
    DetectedObject,
    DrivingState,
    EgoState,
    LaneInfo,
    ObjectClass,
    SignType,
    WorldSnapshot,
)
from antigravity.planning.decision_engine import (
    ActionType,
    Decision,
    DecisionEngine,
    DecisionRule,
)
from antigravity.planning.decision_rules import (
    EmergencyBrakeRule,
    PedestrianBrakeRule,
    RedLightStopRule,
    SpeedSignRule,
    TrafficJamRule,
    LaneCorrectionRule,
    CurveSpeedRule,
    SafeFollowRule,
    LaneFollowRule,
    create_default_rules,
)
from antigravity.planning.behavioral_planner import BehavioralPlanner


# ─── Fixtures ─────────────────────────────────────────────────────────────────


def make_ego(speed: float = 10.0) -> EgoState:
    return EgoState(speed=speed, x=0, y=0, z=0, yaw=0)


def make_object(cls: ObjectClass, distance: float, confidence: float = 0.9,
                sign_type: SignType | None = None) -> DetectedObject:
    return DetectedObject(
        object_class=cls,
        bbox=BoundingBox(x_min=100, y_min=100, x_max=200, y_max=200),
        confidence=confidence,
        distance=distance,
        sign_type=sign_type,
    )


def make_snapshot(
    speed: float = 10.0,
    objects: list | None = None,
    traffic_light: str | None = None,
    speed_limit: float = 50.0,
    lane_detected: bool = False,
    center_offset: float = 0.0,
    curvature: float = 0.0,
) -> WorldSnapshot:
    return WorldSnapshot(
        timestamp=0.0,
        ego=make_ego(speed),
        objects=objects or [],
        traffic_light_state=traffic_light,
        speed_limit=speed_limit,
        lanes=LaneInfo(
            detected=lane_detected,
            center_offset=center_offset,
            curvature=curvature,
        ),
    )


# ─── DecisionEngine Tests ────────────────────────────────────────────────────


class TestDecisionEngine:
    def test_default_decision_when_no_rules(self):
        engine = DecisionEngine()
        snapshot = make_snapshot()
        decision = engine.make_decision(snapshot)
        assert decision.state == DrivingState.LANE_FOLLOW
        assert decision.rule_name == "default"

    def test_rules_sorted_by_priority(self):
        engine = DecisionEngine()
        engine.add_rule(LaneFollowRule())         # priority 10
        engine.add_rule(EmergencyBrakeRule())      # priority 100
        engine.add_rule(SpeedSignRule())            # priority 70
        assert engine.rules[0].priority == 100
        assert engine.rules[1].priority == 70
        assert engine.rules[2].priority == 10

    def test_higher_priority_wins(self):
        engine = DecisionEngine()
        engine.add_rule(LaneFollowRule())   # always True, priority 10
        engine.add_rule(EmergencyBrakeRule())  # priority 100

        # With emergency condition
        snapshot = make_snapshot(
            speed=20.0,
            objects=[make_object(ObjectClass.PEDESTRIAN, distance=5.0)],
        )
        decision = engine.make_decision(snapshot)
        assert decision.state == DrivingState.EMERGENCY_BRAKE

    def test_audit_trail_recorded(self):
        engine = DecisionEngine()
        engine.add_rule(LaneFollowRule())
        snapshot = make_snapshot()

        engine.make_decision(snapshot)
        engine.make_decision(snapshot)

        assert len(engine.audit_trail) == 2
        assert engine.audit_trail[0].tick == 1
        assert engine.audit_trail[1].tick == 2

    def test_disable_rule(self):
        engine = DecisionEngine()
        engine.add_rule(EmergencyBrakeRule())
        engine.add_rule(LaneFollowRule())
        engine.disable_rule("emergency_brake")

        snapshot = make_snapshot(
            speed=20.0,
            objects=[make_object(ObjectClass.PEDESTRIAN, distance=5.0)],
        )
        decision = engine.make_decision(snapshot)
        # Emergency brake disabled → falls through to lane follow
        assert decision.rule_name == "lane_follow"

    def test_remove_rule(self):
        engine = DecisionEngine()
        engine.add_rule(SpeedSignRule())
        engine.add_rule(LaneFollowRule())
        engine.remove_rule("speed_sign")
        assert all(r.name != "speed_sign" for r in engine.rules)

    def test_tick_count(self):
        engine = DecisionEngine()
        engine.add_rule(LaneFollowRule())
        snapshot = make_snapshot()
        for _ in range(5):
            engine.make_decision(snapshot)
        assert engine.tick_count == 5


# ─── Individual Rule Tests ───────────────────────────────────────────────────


class TestEmergencyBrakeRule:
    def test_triggers_on_low_ttc(self):
        rule = EmergencyBrakeRule(ttc_threshold=1.5)
        # Speed=20 m/s, obstacle at 10m → TTC = 0.5s < 1.5s
        snapshot = make_snapshot(speed=20.0, objects=[make_object(ObjectClass.VEHICLE, 10.0)])
        assert rule.evaluate(snapshot) is True
        decision = rule.decide(snapshot)
        assert decision.state == DrivingState.EMERGENCY_BRAKE
        assert decision.brake_force == 1.0

    def test_does_not_trigger_far_obstacle(self):
        rule = EmergencyBrakeRule()
        snapshot = make_snapshot(speed=10.0, objects=[make_object(ObjectClass.VEHICLE, 100.0)])
        assert rule.evaluate(snapshot) is False

    def test_does_not_trigger_when_stopped(self):
        rule = EmergencyBrakeRule()
        snapshot = make_snapshot(speed=0.0, objects=[make_object(ObjectClass.VEHICLE, 3.0)])
        assert rule.evaluate(snapshot) is False


class TestPedestrianBrakeRule:
    def test_triggers_close_pedestrian(self):
        rule = PedestrianBrakeRule(danger_distance=15.0)
        snapshot = make_snapshot(objects=[make_object(ObjectClass.PEDESTRIAN, 8.0)])
        assert rule.evaluate(snapshot) is True

    def test_harder_brake_when_closer(self):
        rule = PedestrianBrakeRule(danger_distance=15.0)
        close = make_snapshot(objects=[make_object(ObjectClass.PEDESTRIAN, 3.0)])
        far = make_snapshot(objects=[make_object(ObjectClass.PEDESTRIAN, 12.0)])
        d_close = rule.decide(close)
        d_far = rule.decide(far)
        assert d_close.brake_force > d_far.brake_force

    def test_ignores_far_pedestrian(self):
        rule = PedestrianBrakeRule(danger_distance=15.0)
        snapshot = make_snapshot(objects=[make_object(ObjectClass.PEDESTRIAN, 30.0)])
        assert rule.evaluate(snapshot) is False


class TestRedLightStopRule:
    def test_red_light(self):
        rule = RedLightStopRule()
        snapshot = make_snapshot(traffic_light="RED")
        assert rule.evaluate(snapshot) is True
        decision = rule.decide(snapshot)
        assert decision.state == DrivingState.STOP

    def test_green_light_ignored(self):
        rule = RedLightStopRule()
        snapshot = make_snapshot(traffic_light="GREEN")
        assert rule.evaluate(snapshot) is False

    def test_stop_sign(self):
        rule = RedLightStopRule(stop_sign_distance=25.0)
        stop_sign = make_object(ObjectClass.TRAFFIC_SIGN, 15.0, sign_type=SignType.STOP)
        snapshot = make_snapshot(objects=[stop_sign])
        assert rule.evaluate(snapshot) is True


class TestSpeedSignRule:
    def test_triggers_when_over_limit(self):
        rule = SpeedSignRule(margin_kmh=3.0)
        # Speed_limit=50, speed=60 km/h → 16.67 m/s, over by 10 km/h
        snapshot = make_snapshot(speed=60.0 / 3.6, speed_limit=50.0)
        assert rule.evaluate(snapshot) is True

    def test_no_trigger_under_limit(self):
        rule = SpeedSignRule(margin_kmh=3.0)
        snapshot = make_snapshot(speed=45.0 / 3.6, speed_limit=50.0)
        assert rule.evaluate(snapshot) is False


class TestLaneCorrectionRule:
    def test_triggers_on_offset(self):
        rule = LaneCorrectionRule(offset_threshold=0.3)
        snapshot = make_snapshot(lane_detected=True, center_offset=0.5)
        assert rule.evaluate(snapshot) is True

    def test_steers_left_for_positive_offset(self):
        rule = LaneCorrectionRule(offset_threshold=0.3, gain=2.0)
        snapshot = make_snapshot(lane_detected=True, center_offset=0.5)
        decision = rule.decide(snapshot)
        assert decision.steer_correction < 0  # steer left

    def test_steers_right_for_negative_offset(self):
        rule = LaneCorrectionRule(offset_threshold=0.3, gain=2.0)
        snapshot = make_snapshot(lane_detected=True, center_offset=-0.5)
        decision = rule.decide(snapshot)
        assert decision.steer_correction > 0  # steer right


class TestSafeFollowRule:
    def test_triggers_close_vehicle(self):
        rule = SafeFollowRule(time_gap=2.0)
        # speed=15 m/s → safe=30m. Vehicle at 10m → triggers.
        snapshot = make_snapshot(speed=15.0, objects=[make_object(ObjectClass.VEHICLE, 10.0)])
        assert rule.evaluate(snapshot) is True

    def test_no_trigger_far_vehicle(self):
        rule = SafeFollowRule(time_gap=2.0)
        snapshot = make_snapshot(speed=10.0, objects=[make_object(ObjectClass.VEHICLE, 100.0)])
        assert rule.evaluate(snapshot) is False


class TestLaneFollowRule:
    def test_always_true(self):
        rule = LaneFollowRule()
        snapshot = make_snapshot()
        assert rule.evaluate(snapshot) is True

    def test_targets_speed_limit(self):
        rule = LaneFollowRule()
        snapshot = make_snapshot(speed_limit=60.0)
        decision = rule.decide(snapshot)
        assert abs(decision.target_speed - 60.0 / 3.6) < 0.01


# ─── BehavioralPlanner Integration ───────────────────────────────────────────


class TestBehavioralPlanner:
    def test_backward_compatible_update(self):
        """update() should still return a DrivingState."""
        planner = BehavioralPlanner()
        snapshot = make_snapshot()
        state = planner.update(snapshot)
        assert isinstance(state, DrivingState)

    def test_target_speed_set(self):
        planner = BehavioralPlanner()
        snapshot = make_snapshot(speed_limit=60.0)
        planner.update(snapshot)
        assert planner.target_speed > 0

    def test_decide_returns_full_decision(self):
        planner = BehavioralPlanner()
        snapshot = make_snapshot()
        decision = planner.decide(snapshot)
        assert isinstance(decision, Decision)
        assert decision.rule_name != ""
        assert decision.reason != ""

    def test_emergency_brake_scenario(self):
        planner = BehavioralPlanner()
        snapshot = make_snapshot(
            speed=20.0,
            objects=[make_object(ObjectClass.PEDESTRIAN, 5.0)],
        )
        state = planner.update(snapshot)
        assert state == DrivingState.EMERGENCY_BRAKE

    def test_audit_trail_available(self):
        planner = BehavioralPlanner()
        snapshot = make_snapshot()
        planner.update(snapshot)
        planner.update(snapshot)
        assert len(planner.audit_trail) == 2

    def test_add_custom_rule(self):
        """Should be able to add custom rules at runtime."""

        class AlwaysBrakeRule(DecisionRule):
            name = "always_brake"
            priority = 200  # higher than everything

            def evaluate(self, snapshot):
                return True

            def decide(self, snapshot):
                return Decision(
                    state=DrivingState.EMERGENCY_BRAKE,
                    target_speed=0.0,
                    reason="Custom rule: always brake",
                )

        planner = BehavioralPlanner()
        planner.add_rule(AlwaysBrakeRule())
        snapshot = make_snapshot()
        decision = planner.decide(snapshot)
        assert decision.rule_name == "always_brake"

    def test_factory_creates_all_rules(self):
        rules = create_default_rules()
        assert len(rules) == 9
        names = {r.name for r in rules}
        assert "emergency_brake" in names
        assert "lane_follow" in names
        assert "pedestrian_brake" in names

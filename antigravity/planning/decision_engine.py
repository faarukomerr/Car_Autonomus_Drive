"""
antigravity.planning.decision_engine — Priority-based rule engine for ADAS decision-making.

Architecture:
    ┌───────────────────────────────────────────────────────────────────────┐
    │                        Decision Engine                               │
    │                                                                       │
    │   WorldSnapshot ──▶ [Rule 1] [Rule 2] ... [Rule N] ──▶ Decision      │
    │                      (priority sorted)                                │
    │                                                                       │
    │   Each rule:                                                          │
    │     1. evaluate(snapshot) → bool   (should this rule fire?)           │
    │     2. decide(snapshot) → Decision (what to do)                       │
    │     3. priority: int               (higher = checked first)           │
    │                                                                       │
    │   First matching rule wins (priority-ordered short-circuit).          │
    │   If no rule matches, the default rule (LANE_FOLLOW) applies.        │
    └───────────────────────────────────────────────────────────────────────┘

Extensibility:
    - Add new rules by subclassing DecisionRule
    - Swap rule-based logic for ML models via the DecisionProvider interface
    - Rules can be enabled/disabled at runtime
    - Full audit trail of which rule fired and why
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Protocol, Type

import structlog

from antigravity.common.data_classes import DrivingState, VehicleCommand, WorldSnapshot

logger = structlog.get_logger(__name__)


# ─── Decision Output ─────────────────────────────────────────────────────────


class ActionType(Enum):
    """Atomic actions the decision engine can command."""
    MAINTAIN = auto()          # Keep current state
    ACCELERATE = auto()        # Increase speed toward target
    DECELERATE = auto()        # Decrease speed (comfort braking)
    BRAKE = auto()             # Firm braking
    EMERGENCY_BRAKE = auto()   # Maximum braking
    STEER_LEFT = auto()        # Lane correction left
    STEER_RIGHT = auto()       # Lane correction right
    STOP = auto()              # Come to controlled stop
    SET_SPEED = auto()         # Set a specific target speed


@dataclass
class Decision:
    """
    The output of the decision engine for one tick.

    Contains the driving state, target speed, steering correction,
    and a list of actions for the control layer to execute.
    """
    state: DrivingState = DrivingState.LANE_FOLLOW
    target_speed: float = 13.89    # m/s (~50 km/h default)
    steer_correction: float = 0.0  # [-1, 1] lateral correction
    brake_force: float = 0.0       # [0, 1] brake intensity
    actions: List[ActionType] = field(default_factory=list)
    rule_name: str = "default"     # which rule produced this decision
    confidence: float = 1.0        # how confident the rule is
    reason: str = ""               # human-readable explanation


@dataclass
class DecisionAuditEntry:
    """One entry in the decision audit trail."""
    tick: int
    rule_name: str
    state: DrivingState
    target_speed: float
    reason: str
    confidence: float


# ─── Rule Interface ───────────────────────────────────────────────────────────


class DecisionRule(ABC):
    """
    Base class for all decision rules.

    To create a new rule:
        1. Subclass DecisionRule
        2. Set `name` and `priority` (higher priority = checked first)
        3. Implement `evaluate()` — return True when this rule should fire
        4. Implement `decide()` — return the Decision to apply

    Example:
        class MyRule(DecisionRule):
            name = "my_rule"
            priority = 50

            def evaluate(self, snapshot):
                return some_condition

            def decide(self, snapshot):
                return Decision(state=..., reason="...")
    """

    name: str = "unnamed"
    priority: int = 0
    enabled: bool = True

    @abstractmethod
    def evaluate(self, snapshot: WorldSnapshot) -> bool:
        """Return True if this rule's conditions are met."""
        ...

    @abstractmethod
    def decide(self, snapshot: WorldSnapshot) -> Decision:
        """Produce a Decision when this rule fires."""
        ...

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name!r} priority={self.priority}>"


# ─── Decision Provider Interface ──────────────────────────────────────────────


class DecisionProvider(Protocol):
    """
    Protocol for decision-making backends.

    This enables swapping the rule engine for an ML model, RL agent,
    or hybrid system in the future — all implement the same interface.
    """

    def make_decision(self, snapshot: WorldSnapshot) -> Decision:
        """Given a world snapshot, produce a driving decision."""
        ...


# ─── Rule-Based Decision Engine ──────────────────────────────────────────────


class DecisionEngine:
    """
    Priority-based rule engine implementing the DecisionProvider protocol.

    Rules are evaluated in descending priority order. The first rule whose
    `evaluate()` returns True wins, and its `decide()` output is used.

    Usage:
        engine = DecisionEngine()
        engine.add_rule(EmergencyBrakeRule())
        engine.add_rule(PedestrianBrakeRule())
        engine.add_rule(SpeedSignRule())
        engine.add_rule(LaneCorrectionRule())

        decision = engine.make_decision(snapshot)
    """

    def __init__(self, default_speed_ms: float = 13.89) -> None:
        self._rules: List[DecisionRule] = []
        self._default_speed = default_speed_ms
        self._tick: int = 0
        self._audit_trail: List[DecisionAuditEntry] = []
        self._max_audit_size: int = 500
        self._last_decision: Decision = Decision()

    # ── Rule Management ───────────────────────────────────────────────────

    def add_rule(self, rule: DecisionRule) -> None:
        """Register a decision rule. Rules are auto-sorted by priority (desc)."""
        self._rules.append(rule)
        self._rules.sort(key=lambda r: r.priority, reverse=True)
        logger.debug("rule_added", name=rule.name, priority=rule.priority)

    def remove_rule(self, name: str) -> None:
        """Remove a rule by name."""
        self._rules = [r for r in self._rules if r.name != name]

    def enable_rule(self, name: str) -> None:
        """Enable a rule by name."""
        for r in self._rules:
            if r.name == name:
                r.enabled = True

    def disable_rule(self, name: str) -> None:
        """Disable a rule by name (temporary, without removing)."""
        for r in self._rules:
            if r.name == name:
                r.enabled = False

    def list_rules(self) -> List[Dict[str, object]]:
        """List all registered rules with their status."""
        return [
            {"name": r.name, "priority": r.priority, "enabled": r.enabled, "type": r.__class__.__name__}
            for r in self._rules
        ]

    # ── Decision Making ───────────────────────────────────────────────────

    def make_decision(self, snapshot: WorldSnapshot) -> Decision:
        """
        Evaluate all rules and return the highest-priority matching decision.

        Rules are evaluated in priority order (highest first). The first rule
        whose `evaluate()` returns True produces the decision.
        """
        self._tick += 1

        for rule in self._rules:
            if not rule.enabled:
                continue

            try:
                if rule.evaluate(snapshot):
                    decision = rule.decide(snapshot)
                    decision.rule_name = rule.name

                    self._record_audit(decision)
                    self._last_decision = decision

                    logger.debug("rule_fired",
                                 rule=rule.name,
                                 state=decision.state.name,
                                 speed=round(decision.target_speed, 2),
                                 reason=decision.reason)

                    return decision

            except Exception:
                logger.exception("rule_evaluation_error", rule=rule.name)

        # No rule matched → default lane follow
        default = Decision(
            state=DrivingState.LANE_FOLLOW,
            target_speed=min(self._default_speed, snapshot.speed_limit / 3.6),
            actions=[ActionType.MAINTAIN],
            rule_name="default",
            reason="No rule matched — maintaining lane follow",
        )
        self._record_audit(default)
        self._last_decision = default
        return default

    # ── Utilities ─────────────────────────────────────────────────────────

    def _record_audit(self, decision: Decision) -> None:
        """Append to the audit trail (ring buffer)."""
        entry = DecisionAuditEntry(
            tick=self._tick,
            rule_name=decision.rule_name,
            state=decision.state,
            target_speed=decision.target_speed,
            reason=decision.reason,
            confidence=decision.confidence,
        )
        self._audit_trail.append(entry)
        if len(self._audit_trail) > self._max_audit_size:
            self._audit_trail = self._audit_trail[-self._max_audit_size:]

    @property
    def last_decision(self) -> Decision:
        return self._last_decision

    @property
    def audit_trail(self) -> List[DecisionAuditEntry]:
        return list(self._audit_trail)

    @property
    def tick_count(self) -> int:
        return self._tick

    @property
    def rules(self) -> List[DecisionRule]:
        return list(self._rules)

    def reset(self) -> None:
        """Reset the engine state."""
        self._tick = 0
        self._audit_trail.clear()
        self._last_decision = Decision()

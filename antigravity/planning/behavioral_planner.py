"""
antigravity.planning.behavioral_planner — High-level driving behavior FSM.

Now powered by the DecisionEngine rule system. The FSM is maintained for
backward compatibility, but all logic is delegated to pluggable rules.

Architecture:
    ┌────────────────┐
    │ WorldSnapshot  │
    └───────┬────────┘
            │
    ┌───────▼────────┐     Rules evaluated in priority order:
    │ DecisionEngine │     100: Emergency Brake
    │  (rule-based)  │      90: Pedestrian Brake
    └───────┬────────┘      80: Red Light Stop
            │               70: Speed Sign
    ┌───────▼────────┐      60: Traffic Jam
    │   Decision     │      50: Lane Correction
    │  (state +      │      40: Curve Speed
    │   target_speed │      30: Safe Follow
    │   + actions)   │      10: Lane Follow (default)
    └───────┬────────┘
            │
    ┌───────▼────────┐
    │   FSM State    │  ← DrivingState enum
    └────────────────┘

Extensibility:
    - Add new rules via engine.add_rule()
    - Swap to ML-based decision provider via set_provider()
    - Enable/disable rules at runtime
"""

from __future__ import annotations

from typing import List, Optional

import structlog

from antigravity.common.constants import KMH_TO_MS
from antigravity.common.data_classes import DrivingState, WorldSnapshot
from antigravity.planning.decision_engine import (
    Decision,
    DecisionAuditEntry,
    DecisionEngine,
    DecisionProvider,
    DecisionRule,
)
from antigravity.planning.decision_rules import create_default_rules

logger = structlog.get_logger(__name__)


class BehavioralPlanner:
    """
    Finite-state machine that decides the high-level driving behavior.

    Internally uses the DecisionEngine to evaluate rules and produce
    decisions. Maintains the FSM state and target speed for the control layer.

    Usage (basic):
        planner = BehavioralPlanner()
        state = planner.update(snapshot)     # returns DrivingState
        speed = planner.target_speed         # m/s

    Usage (advanced):
        planner = BehavioralPlanner()
        decision = planner.decide(snapshot)  # full Decision object
        print(decision.reason)               # why this decision
        print(decision.rule_name)            # which rule fired
    """

    def __init__(
        self,
        default_speed_kmh: float = 50.0,
        rules: Optional[List[DecisionRule]] = None,
    ) -> None:
        """
        Initialize the behavioral planner.

        Args:
            default_speed_kmh: Default cruising speed in km/h.
            rules: Custom list of rules. If None, uses all default rules.
        """
        self._state: DrivingState = DrivingState.LANE_FOLLOW
        self._target_speed: float = default_speed_kmh * KMH_TO_MS
        self._last_decision: Decision = Decision()

        # Initialize the decision engine
        self._engine = DecisionEngine(default_speed_ms=default_speed_kmh * KMH_TO_MS)

        rule_list = rules if rules is not None else create_default_rules()
        for rule in rule_list:
            self._engine.add_rule(rule)

        logger.info("behavioral_planner_initialized",
                     num_rules=len(rule_list),
                     default_speed=default_speed_kmh)

    # ── Public API ────────────────────────────────────────────────────────

    @property
    def state(self) -> DrivingState:
        """Current FSM state."""
        return self._state

    @property
    def target_speed(self) -> float:
        """Current target speed in m/s."""
        return self._target_speed

    @property
    def last_decision(self) -> Decision:
        """The most recent Decision object (includes reason, confidence, etc.)."""
        return self._last_decision

    @property
    def engine(self) -> DecisionEngine:
        """Access the underlying DecisionEngine for rule management."""
        return self._engine

    def update(self, snapshot: WorldSnapshot) -> DrivingState:
        """
        Evaluate the world and transition the FSM.

        This is the primary API — called once per tick.

        Args:
            snapshot: Current world state from sensor fusion.

        Returns:
            The new DrivingState.
        """
        decision = self._engine.make_decision(snapshot)
        self._apply_decision(decision)
        return self._state

    def decide(self, snapshot: WorldSnapshot) -> Decision:
        """
        Full decision API — returns the complete Decision object.

        Use this when you need the reason, confidence, or steer correction.
        """
        decision = self._engine.make_decision(snapshot)
        self._apply_decision(decision)
        return decision

    # ── Rule Management (convenience wrappers) ────────────────────────────

    def add_rule(self, rule: DecisionRule) -> None:
        """Add a custom decision rule."""
        self._engine.add_rule(rule)

    def remove_rule(self, name: str) -> None:
        """Remove a rule by name."""
        self._engine.remove_rule(name)

    def enable_rule(self, name: str) -> None:
        """Enable a previously disabled rule."""
        self._engine.enable_rule(name)

    def disable_rule(self, name: str) -> None:
        """Disable a rule without removing it."""
        self._engine.disable_rule(name)

    # ── Provider Swap ─────────────────────────────────────────────────────

    def set_provider(self, provider: DecisionProvider) -> None:
        """
        Replace the rule engine with a custom decision provider.

        This enables swapping to an ML model, RL agent, or hybrid system.

        Example:
            class MyMLProvider:
                def make_decision(self, snapshot):
                    return Decision(...)

            planner.set_provider(MyMLProvider())
        """
        self._engine = provider  # type: ignore[assignment]
        logger.info("decision_provider_swapped", provider=type(provider).__name__)

    # ── Audit ─────────────────────────────────────────────────────────────

    @property
    def audit_trail(self) -> List[DecisionAuditEntry]:
        """Access the decision audit trail."""
        return self._engine.audit_trail

    # ── Internal ──────────────────────────────────────────────────────────

    def _apply_decision(self, decision: Decision) -> None:
        """Apply a decision to the FSM state."""
        old_state = self._state
        self._state = decision.state
        self._target_speed = decision.target_speed
        self._last_decision = decision

        if old_state != self._state:
            logger.info("fsm_transition",
                        from_state=old_state.name,
                        to_state=self._state.name,
                        rule=decision.rule_name,
                        reason=decision.reason)

    def reset(self) -> None:
        """Reset the planner to initial state."""
        self._state = DrivingState.LANE_FOLLOW
        self._target_speed = self._engine._default_speed
        self._last_decision = Decision()
        self._engine.reset()

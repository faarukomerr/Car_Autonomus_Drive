"""
antigravity.core.event_bus — Lightweight publish/subscribe event bus.

Enables decoupled communication between modules. Any module can publish
events and any module can subscribe to events by topic.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Dict, List

import structlog

logger = structlog.get_logger(__name__)


class EventBus:
    """
    Simple synchronous publish/subscribe event bus.

    Usage:
        bus = EventBus()
        bus.subscribe("object_detected", handler_func)
        bus.publish("object_detected", detected_object)
    """

    def __init__(self) -> None:
        self._subscribers: Dict[str, List[Callable]] = defaultdict(list)

    def subscribe(self, topic: str, handler: Callable[[Any], None]) -> None:
        """Subscribe a handler to a topic."""
        self._subscribers[topic].append(handler)
        logger.debug("subscribed", topic=topic, handler=handler.__name__)

    def unsubscribe(self, topic: str, handler: Callable[[Any], None]) -> None:
        """Remove a handler from a topic."""
        if handler in self._subscribers[topic]:
            self._subscribers[topic].remove(handler)

    def publish(self, topic: str, data: Any = None) -> None:
        """Publish data to all handlers subscribed to a topic."""
        handlers = self._subscribers.get(topic, [])
        for handler in handlers:
            try:
                handler(data)
            except Exception:
                logger.exception("handler_error", topic=topic, handler=handler.__name__)

    def clear(self) -> None:
        """Remove all subscriptions."""
        self._subscribers.clear()

    @property
    def topics(self) -> List[str]:
        """List of active topics."""
        return list(self._subscribers.keys())

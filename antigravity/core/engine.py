"""
antigravity.core.engine — Main tick-based engine orchestrating the ADAS pipeline.

The engine drives the synchronous sense → perceive → plan → act loop at a
configurable tick rate. Each pipeline stage is a pluggable callable.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable, List, Optional

import structlog

if TYPE_CHECKING:
    from antigravity.core.config import ConfigManager

logger = structlog.get_logger(__name__)


class Engine:
    """
    Core engine that runs the ADAS pipeline in a deterministic tick loop.

    Usage:
        engine = Engine(config)
        engine.register_stage("sense", sensor_manager.tick)
        engine.register_stage("perceive", perception_pipeline.tick)
        engine.register_stage("plan", planner.tick)
        engine.register_stage("act", controller.tick)
        engine.run()
    """

    def __init__(self, config: ConfigManager) -> None:
        self._config = config
        self._tick_rate: int = config.get("simulation.tick_rate", 20)
        self._tick_interval: float = 1.0 / self._tick_rate
        self._stages: List[tuple[str, Callable]] = []
        self._running: bool = False
        self._tick_count: int = 0

    def register_stage(self, name: str, callback: Callable) -> None:
        """Register a pipeline stage to be executed each tick."""
        self._stages.append((name, callback))
        logger.info("stage_registered", stage=name)

    def run(self, max_ticks: Optional[int] = None) -> None:
        """Start the main loop."""
        self._running = True
        self._tick_count = 0
        logger.info("engine_started", tick_rate=self._tick_rate)

        try:
            while self._running:
                tick_start = time.perf_counter()

                self._execute_tick()
                self._tick_count += 1

                if max_ticks is not None and self._tick_count >= max_ticks:
                    logger.info("max_ticks_reached", ticks=self._tick_count)
                    break

                # Maintain tick rate
                elapsed = time.perf_counter() - tick_start
                sleep_time = self._tick_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                elif elapsed > self._tick_interval * 1.5:
                    logger.warning(
                        "tick_overrun",
                        elapsed_ms=round(elapsed * 1000, 1),
                        budget_ms=round(self._tick_interval * 1000, 1),
                    )

        except KeyboardInterrupt:
            logger.info("engine_interrupted")
        finally:
            self.stop()

    def _execute_tick(self) -> None:
        """Run all registered stages in order."""
        for name, callback in self._stages:
            try:
                callback()
            except Exception:
                logger.exception("stage_error", stage=name, tick=self._tick_count)

    def stop(self) -> None:
        """Stop the engine."""
        self._running = False
        logger.info("engine_stopped", total_ticks=self._tick_count)

    @property
    def tick_count(self) -> int:
        return self._tick_count

    @property
    def is_running(self) -> bool:
        return self._running

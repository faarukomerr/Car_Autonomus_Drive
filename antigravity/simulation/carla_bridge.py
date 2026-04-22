"""
antigravity.simulation.carla_bridge — Production CARLA server connection manager.

Manages the full lifecycle of a CARLA simulation session:

    ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
    │   Connect   │────▶│  Configure  │────▶│   Run Loop  │
    │  (client)   │     │  (map, sync │     │  (tick,     │
    │             │     │   weather)  │     │   NPCs)     │
    └─────────────┘     └─────────────┘     └──────┬──────┘
                                                    │
                                             ┌──────▼──────┐
                                             │  Disconnect │
                                             │  (cleanup)  │
                                             └─────────────┘

Features:
    - Synchronous mode management with automatic cleanup
    - Map loading with validation
    - NPC traffic spawning (vehicles + pedestrians)
    - Weather presets and custom weather
    - Traffic manager integration
    - Graceful signal handling (Ctrl+C cleanup)
    - Context manager support (with statement)
"""

from __future__ import annotations

import random
import signal
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import structlog

logger = structlog.get_logger(__name__)

try:
    import carla
except ImportError:
    carla = None  # type: ignore[assignment]


# ─── Configuration ────────────────────────────────────────────────────────────


@dataclass
class BridgeConfig:
    """CARLA connection and world configuration."""
    host: str = "localhost"
    port: int = 2000
    timeout: float = 10.0
    map_name: str = "Town03"
    sync_mode: bool = True
    tick_rate: int = 20
    # NPC traffic
    num_vehicles: int = 30
    num_walkers: int = 20
    # Weather
    weather_preset: str = "ClearNoon"
    # Traffic manager
    tm_port: int = 8000
    global_speed_limit_diff: float = -20.0  # % below speed limit


# ─── Weather Presets ──────────────────────────────────────────────────────────


WEATHER_PRESETS: Dict[str, str] = {
    "ClearNoon": "ClearNoon",
    "CloudyNoon": "CloudyNoon",
    "WetNoon": "WetNoon",
    "WetCloudyNoon": "WetCloudyNoon",
    "MidRainyNoon": "MidRainyNoon",
    "HardRainNoon": "HardRainNoon",
    "SoftRainNoon": "SoftRainNoon",
    "ClearSunset": "ClearSunset",
    "CloudySunset": "CloudySunset",
    "WetSunset": "WetSunset",
    "HardRainSunset": "HardRainSunset",
    "ClearNight": "ClearNight",
    "CloudyNight": "CloudyNight",
}


# ─── Bridge ───────────────────────────────────────────────────────────────────


class CarlaBridge:
    """
    Manages the CARLA simulator connection, world configuration, and NPC spawning.

    Supports context manager usage for automatic cleanup:

        with CarlaBridge(config) as bridge:
            bridge.spawn_traffic()
            while True:
                bridge.tick()

    Or manual lifecycle:

        bridge = CarlaBridge(config)
        bridge.connect()
        bridge.spawn_traffic()
        ...
        bridge.disconnect()
    """

    def __init__(self, config: Optional[BridgeConfig] = None) -> None:
        self._cfg = config or BridgeConfig()
        self._client: Optional[Any] = None
        self._world: Optional[Any] = None
        self._original_settings: Optional[Any] = None
        self._traffic_manager: Optional[Any] = None

        # NPC actors for cleanup
        self._npc_vehicles: List[Any] = []
        self._npc_walkers: List[Any] = []
        self._npc_walker_controllers: List[Any] = []

        # Signal handler
        self._original_sigint = None

    # ── Context Manager ───────────────────────────────────────────────────

    def __enter__(self) -> CarlaBridge:
        self.connect()
        return self

    def __exit__(self, *args) -> None:
        self.disconnect()

    # ── Connection ────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Connect to the CARLA server and configure the world."""
        if carla is None:
            raise RuntimeError(
                "CARLA Python API not installed. Run: pip install carla==0.9.15"
            )

        # Install signal handler for clean shutdown
        self._original_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._signal_handler)

        self._client = carla.Client(self._cfg.host, self._cfg.port)
        self._client.set_timeout(self._cfg.timeout)

        # Load map
        self._load_map(self._cfg.map_name)

        # Save original settings for restoration on disconnect
        self._original_settings = self._world.get_settings()

        # Enable synchronous mode
        if self._cfg.sync_mode:
            settings = self._world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = 1.0 / self._cfg.tick_rate
            settings.no_rendering_mode = False
            self._world.apply_settings(settings)

        # Configure traffic manager
        self._traffic_manager = self._client.get_trafficmanager(self._cfg.tm_port)
        self._traffic_manager.set_synchronous_mode(self._cfg.sync_mode)
        self._traffic_manager.set_global_distance_to_leading_vehicle(2.5)

        # Set weather
        self.set_weather(self._cfg.weather_preset)

        logger.info(
            "carla_connected",
            host=self._cfg.host,
            port=self._cfg.port,
            map=self._world.get_map().name,
            sync=self._cfg.sync_mode,
            tick_rate=self._cfg.tick_rate,
        )

    def _load_map(self, map_name: str) -> None:
        """Load a CARLA map by name, with fallback to current map."""
        available = [m.split("/")[-1] for m in self._client.get_available_maps()]

        if map_name in available:
            self._world = self._client.load_world(map_name)
            logger.info("map_loaded", map=map_name)
        else:
            self._world = self._client.get_world()
            current = self._world.get_map().name.split("/")[-1]
            logger.warning("map_not_found",
                           requested=map_name,
                           available=available[:5],
                           using=current)

    # ── Simulation Control ────────────────────────────────────────────────

    def tick(self) -> int:
        """
        Advance the simulation by one step.

        Returns:
            The frame number of this tick.
        """
        if self._world is None:
            raise RuntimeError("Not connected. Call connect() first.")
        frame = self._world.tick()
        return frame

    # ── NPC Traffic ───────────────────────────────────────────────────────

    def spawn_traffic(
        self,
        num_vehicles: Optional[int] = None,
        num_walkers: Optional[int] = None,
    ) -> None:
        """
        Spawn NPC vehicles and pedestrian walkers.

        Args:
            num_vehicles: Override config value.
            num_walkers: Override config value.
        """
        n_veh = num_vehicles if num_vehicles is not None else self._cfg.num_vehicles
        n_walk = num_walkers if num_walkers is not None else self._cfg.num_walkers

        self._spawn_npc_vehicles(n_veh)
        self._spawn_npc_walkers(n_walk)

    def _spawn_npc_vehicles(self, count: int) -> None:
        """Batch-spawn NPC vehicles with autopilot."""
        bp_lib = self._world.get_blueprint_library()
        vehicle_bps = bp_lib.filter("vehicle.*")

        # Exclude problematic vehicles (bikes can be unstable)
        vehicle_bps = [bp for bp in vehicle_bps
                       if int(bp.get_attribute("number_of_wheels")) >= 4]

        spawn_points = self._world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        batch = []
        for i in range(min(count, len(spawn_points))):
            bp = random.choice(vehicle_bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", random.choice(bp.get_attribute("color").recommended_values))
            transform = spawn_points[i]
            batch.append(carla.command.SpawnActor(bp, transform).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, self._cfg.tm_port)
            ))

        results = self._client.apply_batch_sync(batch, self._cfg.sync_mode)
        self._npc_vehicles = [r.actor_id for r in results if not r.error]

        logger.info("npc_vehicles_spawned",
                     requested=count,
                     spawned=len(self._npc_vehicles))

    def _spawn_npc_walkers(self, count: int) -> None:
        """Spawn pedestrian walkers with AI controllers."""
        bp_lib = self._world.get_blueprint_library()
        walker_bps = bp_lib.filter("walker.pedestrian.*")
        controller_bp = bp_lib.find("controller.ai.walker")

        # Get random spawn locations for walkers
        spawn_locations = []
        for _ in range(count):
            loc = self._world.get_random_location_from_navigation()
            if loc is not None:
                spawn_locations.append(carla.Transform(loc))

        # Spawn walkers
        walker_batch = [carla.command.SpawnActor(random.choice(walker_bps), t)
                        for t in spawn_locations]
        walker_results = self._client.apply_batch_sync(walker_batch, self._cfg.sync_mode)
        walker_ids = [r.actor_id for r in walker_results if not r.error]

        # Spawn AI controllers
        controller_batch = [
            carla.command.SpawnActor(controller_bp, carla.Transform(), wid)
            for wid in walker_ids
        ]
        ctrl_results = self._client.apply_batch_sync(controller_batch, self._cfg.sync_mode)
        controller_ids = [r.actor_id for r in ctrl_results if not r.error]

        self._npc_walkers = walker_ids
        self._npc_walker_controllers = controller_ids

        # Tick once so controllers initialize, then start walking
        self._world.tick()
        all_actors = self._world.get_actors(controller_ids)
        for actor in all_actors:
            actor.start()
            actor.go_to_location(self._world.get_random_location_from_navigation())
            actor.set_max_speed(1.0 + random.random() * 1.5)

        logger.info("npc_walkers_spawned",
                     requested=count,
                     spawned=len(walker_ids))

    def destroy_traffic(self) -> None:
        """Remove all spawned NPC actors."""
        # Stop walker controllers
        all_ctrl = self._world.get_actors(self._npc_walker_controllers)
        for ctrl in all_ctrl:
            ctrl.stop()

        # Batch destroy
        ids = self._npc_vehicles + self._npc_walkers + self._npc_walker_controllers
        if ids:
            self._client.apply_batch_sync(
                [carla.command.DestroyActor(x) for x in ids],
                self._cfg.sync_mode,
            )
        self._npc_vehicles.clear()
        self._npc_walkers.clear()
        self._npc_walker_controllers.clear()

        logger.info("npc_traffic_destroyed")

    # ── Weather ───────────────────────────────────────────────────────────

    def set_weather(self, preset: str = "ClearNoon") -> None:
        """Apply a weather preset."""
        if carla is None:
            return
        weather_attr = getattr(carla.WeatherParameters, preset, None)
        if weather_attr is not None:
            self._world.set_weather(weather_attr)
        else:
            logger.warning("weather_preset_not_found",
                           preset=preset,
                           available=list(WEATHER_PRESETS.keys()))
            self._world.set_weather(carla.WeatherParameters.ClearNoon)
        logger.info("weather_set", preset=preset)

    def set_custom_weather(
        self,
        cloudiness: float = 0.0,
        precipitation: float = 0.0,
        sun_altitude: float = 70.0,
        fog_density: float = 0.0,
    ) -> None:
        """Set custom weather parameters."""
        weather = carla.WeatherParameters(
            cloudiness=cloudiness,
            precipitation=precipitation,
            precipitation_deposits=precipitation * 0.5,
            sun_altitude_angle=sun_altitude,
            fog_density=fog_density,
        )
        self._world.set_weather(weather)

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def world(self) -> Any:
        if self._world is None:
            raise RuntimeError("Not connected. Call connect() first.")
        return self._world

    @property
    def client(self) -> Any:
        if self._client is None:
            raise RuntimeError("Not connected. Call connect() first.")
        return self._client

    @property
    def traffic_manager(self) -> Any:
        return self._traffic_manager

    @property
    def map_name(self) -> str:
        if self._world:
            return self._world.get_map().name.split("/")[-1]
        return "N/A"

    @property
    def is_connected(self) -> bool:
        return self._world is not None

    # ── Cleanup ───────────────────────────────────────────────────────────

    def disconnect(self) -> None:
        """Destroy all NPCs, restore settings, and disconnect."""
        try:
            self.destroy_traffic()
        except Exception:
            logger.exception("traffic_cleanup_error")

        if self._world and self._original_settings:
            try:
                self._world.apply_settings(self._original_settings)
            except Exception:
                logger.exception("settings_restore_error")

        # Restore original signal handler
        if self._original_sigint:
            signal.signal(signal.SIGINT, self._original_sigint)

        self._world = None
        self._client = None
        logger.info("carla_disconnected")

    def _signal_handler(self, sig, frame) -> None:
        """Handle Ctrl+C gracefully."""
        logger.info("signal_received", signal=sig)
        self.disconnect()
        sys.exit(0)

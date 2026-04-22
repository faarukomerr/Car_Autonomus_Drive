"""
antigravity.core.config — Configuration manager with YAML loading and typed access.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
import structlog

logger = structlog.get_logger(__name__)

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


class ConfigManager:
    """
    Loads YAML configuration files and provides dot-notation access.

    Usage:
        config = ConfigManager("configs/default.yaml")
        tick_rate = config.get("simulation.tick_rate", 20)
    """

    def __init__(self, config_path: Optional[str] = None) -> None:
        path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
        self._data: dict = {}
        self._load(path)

    def _load(self, path: Path) -> None:
        """Load a YAML file into the config store."""
        if not path.exists():
            logger.warning("config_not_found", path=str(path))
            return
        with open(path) as f:
            self._data = yaml.safe_load(f) or {}
        logger.info("config_loaded", path=str(path))

    def merge(self, override_path: str) -> None:
        """Merge another YAML file on top of the current config (overrides)."""
        path = Path(override_path)
        if not path.exists():
            logger.warning("override_not_found", path=str(path))
            return
        with open(path) as f:
            overrides = yaml.safe_load(f) or {}
        self._deep_merge(self._data, overrides)
        logger.info("config_merged", path=str(path))

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a config value using dot notation.

        Example: config.get("simulation.tick_rate", 20)
        """
        keys = key.split(".")
        value = self._data
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    @property
    def raw(self) -> dict:
        """Access the raw config dictionary."""
        return self._data

    @staticmethod
    def _deep_merge(base: dict, override: dict) -> None:
        """Recursively merge override into base."""
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                ConfigManager._deep_merge(base[key], value)
            else:
                base[key] = value

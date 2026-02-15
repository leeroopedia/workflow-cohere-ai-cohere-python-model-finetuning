"""
Configuration loading utility.

Loads YAML configuration files and applies command-line overrides.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logger.info("Loaded config from %s", config_path)
    return config


def apply_overrides(config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Apply flat key=value overrides to a nested config dict.

    Supports dotted keys like 'hyperparameters.train_epochs=5'.

    Args:
        config: Base configuration dictionary.
        overrides: Dictionary of dotted-key overrides.

    Returns:
        Updated configuration dictionary.
    """
    for key, value in overrides.items():
        parts = key.split(".")
        d = config
        for part in parts[:-1]:
            if part not in d:
                d[part] = {}
            d = d[part]
        d[parts[-1]] = value
        logger.debug("Override: %s = %s", key, value)

    return config

"""Shared YAML configuration support for deployment entry points."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable

import yaml


CONFIG_ROOT = Path(__file__).resolve().parent / "configs"


def default_config_path(file_name: str) -> str:
    return str(CONFIG_ROOT / file_name)


def load_yaml_config(file_path: str | Path) -> Dict[str, Any]:
    config_path = Path(file_path).expanduser()
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file) or {}
    if not isinstance(config, dict):
        raise ValueError(f"config '{config_path}' must contain a YAML mapping")
    return config


def configured_parser(
    description: str,
    default_config: str,
    required_keys: Iterable[str] = (),
) -> argparse.ArgumentParser:
    """Build a parser whose defaults come from a YAML file.

    Only arguments explicitly added by the caller remain command-line
    overrides. Other YAML keys are still exposed on the parsed namespace.
    """
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=default_config)
    known, _ = bootstrap.parse_known_args()

    config_path = Path(known.config).expanduser()
    try:
        config = load_yaml_config(config_path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        bootstrap.error(f"cannot load config '{config_path}': {exc}")

    missing = sorted(set(required_keys) - config.keys())
    if missing:
        bootstrap.error(
            f"config '{config_path}' is missing required keys: {', '.join(missing)}"
        )

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        default=str(config_path),
        help="Path to the YAML configuration file.",
    )
    parser.set_defaults(**config)
    return parser

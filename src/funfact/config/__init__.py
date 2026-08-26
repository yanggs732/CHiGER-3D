from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml


def get_default_config() -> dict[str, Any]:
    """Load and return the packaged default pipeline configuration."""
    config_text = (files(__name__) / "default_config.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(config_text)


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Load a pipeline YAML file with optional recursive ``extends``.

    Existing standalone configuration files retain their original behavior.
    Experiment variants can now override a small number of keys without
    copying an entire detector/mapping configuration and risking drift.
    """

    return _load_config_mapping(Path(path).resolve(), stack=())


def _load_config_mapping(path: Path, *, stack: tuple[Path, ...]) -> dict[str, Any]:
    if path in stack:
        chain = " -> ".join(str(value) for value in (*stack, path))
        raise ValueError(f"Cyclic pipeline config inheritance: {chain}")
    value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(value, dict):
        raise TypeError(f"Pipeline config must be a mapping: {path}")
    parent = value.pop("extends", None)
    parents = parent if isinstance(parent, list) else ([parent] if parent else [])
    merged: dict[str, Any] = {}
    for parent_value in parents:
        parent_path = Path(str(parent_value))
        if not parent_path.is_absolute():
            parent_path = path.parent / parent_path
        merged = _deep_merge(
            merged,
            _load_config_mapping(parent_path.resolve(), stack=(*stack, path)),
        )
    return _deep_merge(merged, value)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


__all__ = ["get_default_config", "load_config_file"]

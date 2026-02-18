from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


class ConfigError(RuntimeError):
    pass


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config root must be a mapping: {path}")
    return data


def load_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path).resolve()
    cfg = _load_yaml(cfg_path)
    extends = cfg.pop("extends", None)
    if extends is None:
        return cfg

    base_path = (cfg_path.parent / extends).resolve()
    base_cfg = load_config(base_path)
    return _deep_merge(base_cfg, cfg)


def get_required(cfg: dict[str, Any], *keys: str) -> Any:
    current: Any = cfg
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            joined = ".".join(keys)
            raise ConfigError(f"Missing required config key: {joined}")
        current = current[key]
    return current


def ensure_paths(cfg: dict[str, Any], keys: list[str]) -> None:
    paths = cfg.get("paths", {})
    for key in keys:
        path = Path(paths[key])
        path.mkdir(parents=True, exist_ok=True)

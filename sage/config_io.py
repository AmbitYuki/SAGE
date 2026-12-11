from __future__ import annotations

import json
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

from .config import SAGEConfig

PRESETS = {"full": SAGEConfig, "tiny": SAGEConfig.tiny}


def _coerce(current: Any, value: Any) -> Any:
    if isinstance(current, bool):
        if isinstance(value, str):
            return value.lower() in ("1", "true", "yes", "y")
        return bool(value)
    if isinstance(current, tuple):
        return tuple(value) if isinstance(value, (list, tuple)) else (value,)
    if isinstance(current, int) and not isinstance(current, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return value


def set_by_path(cfg: SAGEConfig, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    obj: Any = cfg
    for p in parts[:-1]:
        if not hasattr(obj, p):
            raise KeyError(f"unknown config section '{p}' in '{dotted}'")
        obj = getattr(obj, p)
    leaf = parts[-1]
    if not hasattr(obj, leaf):
        raise KeyError(f"unknown config field '{dotted}'")
    setattr(obj, leaf, _coerce(getattr(obj, leaf), value))


def apply_overrides(cfg: SAGEConfig, overrides: Iterable[str]) -> SAGEConfig:
    """Apply ``section.field=value`` overrides; values are parsed as YAML scalars."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override '{item}' must have the form section.field=value")
        key, raw = item.split("=", 1)
        set_by_path(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def load_config(source: Optional[str] = None, preset: str = "full", overrides: Iterable[str] = ()) -> SAGEConfig:
    """Load a configuration from a preset name, a JSON/YAML file, or both (file values override the preset)."""
    cfg = PRESETS[preset]()
    if source:
        path = Path(source)
        with open(path) as f:
            data = yaml.safe_load(f) if path.suffix in (".yaml", ".yml") else json.load(f)
        cfg = SAGEConfig.from_dict(data or {}) if "dynamics" in (data or {}) else _merge(cfg, data or {})
    return apply_overrides(cfg, overrides)


def _merge(cfg: SAGEConfig, data: Dict[str, Any]) -> SAGEConfig:
    for key, val in data.items():
        if isinstance(val, dict):
            for k2, v2 in val.items():
                set_by_path(cfg, f"{key}.{k2}", v2)
        else:
            set_by_path(cfg, key, val)
    return cfg


def diff_config(cfg: SAGEConfig, base: Optional[SAGEConfig] = None) -> Dict[str, Any]:
    """Fields of ``cfg`` that differ from ``base`` (default: paper-scale configuration)."""
    base = base or SAGEConfig()
    out: Dict[str, Any] = {}
    for sec in fields(cfg):
        a, b = getattr(cfg, sec.name), getattr(base, sec.name)
        if is_dataclass(a):
            for f_ in fields(a):
                if getattr(a, f_.name) != getattr(b, f_.name):
                    out[f"{sec.name}.{f_.name}"] = getattr(a, f_.name)
    return out


def dump_yaml(cfg: SAGEConfig, path: str) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)

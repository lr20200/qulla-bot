"""Loads config.yaml and secrets from .env / environment variables."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


class Config(dict):
    """dict with attribute access: cfg.breakout.min_adr_pct"""

    def __getattr__(self, item: str) -> Any:
        try:
            v = self[item]
        except KeyError as e:
            raise AttributeError(item) from e
        return Config(v) if isinstance(v, dict) and not isinstance(v, Config) else v

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def load_env(path: Path | None = None) -> None:
    """Minimal .env reader (KEY=VALUE lines). Real environment variables win."""
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    load_env()
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if overrides:
        data = _deep_merge(data, overrides)
    cfg = _to_config(data)
    for key in ("state", "cache", "reports"):
        p = Path(cfg["paths"][key])
        cfg["paths"][key] = str(p if p.is_absolute() else ROOT / p)
    return cfg


def _to_config(d: Any) -> Any:
    if isinstance(d, dict):
        return Config({k: _to_config(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_to_config(v) for v in d]
    return d


def secret(name: str) -> str | None:
    v = os.environ.get(name)
    return v if v else None

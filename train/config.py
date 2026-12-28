"""YAML configs with `_base:` inheritance and `a.b=value` command-line overrides."""

import os
from pathlib import Path

import yaml


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path, overrides=()) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    if "_base" in cfg:
        cfg = _merge(load_config(path.parent / cfg.pop("_base")), cfg)
    for o in overrides:
        key, val = o.split("=", 1)
        d = cfg
        *parents, last = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(val)
    return cfg


def runs_dir() -> Path:
    return Path(os.environ.get("TSFM_RUNS", "runs"))


def data_dir() -> Path:
    return Path(os.environ.get("TSFM_DATA", "data"))

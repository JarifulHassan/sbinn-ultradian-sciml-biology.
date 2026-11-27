"""YAML configuration: load a file from configs/, merge overrides, apply --set KEY=VALUE, save."""
import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"


def load_yaml(name):
    """Load `name` (a path, or a file name inside configs/)."""
    path = Path(name) if os.path.exists(name) else CONFIG_DIR / name
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def merge(base, over):
    """Recursive dict merge: values in `over` replace those in `base` (returns a new dict)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _parse(value):
    v = yaml.safe_load(value)
    if isinstance(v, str):     # PyYAML reads "1e-3" as text
        try:
            return float(v)
        except ValueError:
            pass
    return v


def apply_overrides(cfg, items):
    """items: ["training.lr=5.0e-4", "loss.weights.ode=[1,1,0.1,1,1,1]", ...]"""
    for item in items:
        key, _, value = item.partition("=")
        if not _:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        node, parts = cfg, key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        if parts[-1] not in node:
            print(f"warning: --set adds a new key {key!r}")
        node[parts[-1]] = _parse(value)
    return cfg


def save_yaml(cfg, path):
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, default_flow_style=None)

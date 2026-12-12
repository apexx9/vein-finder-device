"""Load JSON config with defaults and dotted command-line overrides."""
from __future__ import annotations

import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, "config.json")


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | None = None, overrides: list[str] | None = None) -> dict:
    with open(DEFAULT_PATH) as f:
        cfg = json.load(f)
    if path and os.path.abspath(path) != DEFAULT_PATH:
        with open(path) as f:
            cfg = _deep_merge(cfg, json.load(f))
    for item in overrides or []:
        # e.g. "processing.method=adaptive" or "network.bbb_host=10.0.0.5"
        key, _, raw = item.partition("=")
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            val = raw
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return cfg


def resolve(path: str) -> str:
    """Paths in the config are relative to the pi/ folder."""
    return path if os.path.isabs(path) else os.path.join(HERE, path)

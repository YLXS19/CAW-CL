"""YAML configuration loading with `_base_` inheritance and command-line overrides."""
import copy
import os

import yaml


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_yaml(path):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base is not None:
        base_cfg = _load_yaml(os.path.join(os.path.dirname(path), base))
        cfg = _merge(base_cfg, cfg)
    return cfg


def apply_overrides(cfg, overrides):
    """Apply overrides of the form `section.key=value` (value parsed as YAML)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        node = cfg
        keys = dotted.split(".")
        for k in keys[:-1]:
            if not isinstance(node.get(k), dict):
                raise KeyError(f"Unknown config section {k!r} in {dotted!r}")
            node = node[k]
        if keys[-1] not in node:
            raise KeyError(f"Unknown config key {dotted!r}")
        value = yaml.safe_load(raw)
        if isinstance(value, str):  # PyYAML reads "1e-4" (no dot) as a string
            try:
                value = float(value)
            except ValueError:
                pass
        old = node[keys[-1]]
        if isinstance(old, (int, float)) and not isinstance(old, bool):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{dotted} expects a number, got {raw!r}")
            value = type(old)(value) if isinstance(old, float) or float(value).is_integer() else value
        node[keys[-1]] = value
    return cfg


def load_config(path, overrides=None):
    cfg = apply_overrides(_load_yaml(path), overrides)
    if cfg.get("dataset") is None:
        raise ValueError(f"{path}: `dataset` is not set")
    if cfg["sampler"].get("alpha") is None:
        raise ValueError(f"{path}: `sampler.alpha` is not set")
    return cfg

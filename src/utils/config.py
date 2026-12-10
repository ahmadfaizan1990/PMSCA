"""YAML inheritance, strict dot-key overrides, and validation."""

import copy
import math
from pathlib import Path

import yaml


def merge(base, update, strict=False, prefix=""):
    for key, value in update.items():
        if strict and key not in base:
            raise ValueError(f"Unknown configuration key: {prefix}{key}")
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value, strict, f"{prefix}{key}.")
        else:
            base[key] = copy.deepcopy(value)
    return base


def load_config(path, overrides=(), _seen=None):
    path = Path(path).resolve()
    seen = set() if _seen is None else _seen
    if path in seen:
        raise ValueError("Circular YAML extends chain")
    seen.add(path)
    with path.open() as f:
        values = yaml.safe_load(f)
    if not isinstance(values, dict):
        raise ValueError("The configuration must be a mapping")
    parent = values.pop("extends", None)
    config = (
        merge(load_config(path.parent / parent, _seen=seen), values, strict=True)
        if parent
        else values
    )
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Expected key=value override, got {item!r}")
        key, raw = item.split("=", 1)
        node, parts = config, key.split(".")
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                raise ValueError(f"Unknown override: {key}")
            node = node[part]
        if parts[-1] not in node:
            raise ValueError(f"Unknown override: {key}")
        value = yaml.safe_load(raw)
        expected = node[parts[-1]]
        if isinstance(expected, bool) and not isinstance(value, bool):
            raise ValueError(f"{key} requires true or false")
        if isinstance(expected, float):
            try:
                value = float(value)
            except (ValueError, TypeError) as error:
                raise ValueError(f"{key} requires a number") from error
            if not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
        elif isinstance(expected, int) and not isinstance(expected, bool):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{key} requires an integer")
        elif not isinstance(value, type(expected)):
            raise ValueError(f"{key} requires {type(expected).__name__}")
        node[parts[-1]] = value
    validate_config(config)
    return config


def validate_config(c):
    for key in ("data", "model", "training", "loss", "evaluation", "logging"):
        if key not in c or not isinstance(c[key], dict):
            raise ValueError(f"Missing configuration section {key}")
    d, m, t, e = c["data"], c["model"], c["training"], c["evaluation"]
    for key in ("patch_size", "spacing"):
        if len(d[key]) != 3 or min(d[key]) <= 0:
            raise ValueError(f"data.{key} must contain three positive values")
    if any(int(v) != v or v % 16 for v in d["patch_size"]):
        raise ValueError("Patch sizes must be integer multiples of 16")
    if d["num_workers"] < 0 or d["num_folds"] < 3 or not 0 < d["val_fraction"] < 1:
        raise ValueError("Invalid worker count or patient split configuration")
    if not 0 < d["consensus_threshold"] <= 1 or d["hu_range"][0] >= d["hu_range"][1]:
        raise ValueError("Invalid consensus threshold or HU range")
    if len(m["fusion_grid"]) != 3 or len(m["token_patch"]) != 3:
        raise ValueError("Fusion grid and transformer patch must have three dimensions")
    if any(
        g <= 0 or p <= 0 or g % p for g, p in zip(m["fusion_grid"], m["token_patch"], strict=True)
    ):
        raise ValueError(
            "Token patch must divide the fusion grid; literal P=64 is not feasible here"
        )
    if m["embed_dim"] % m["attention_heads"]:
        raise ValueError("Attention heads must divide embedding width")
    for key in ("epochs", "batch_size", "accumulate_steps", "restart_epochs"):
        if t[key] < 1:
            raise ValueError(f"training.{key} must be positive")
    if not 0 < e["threshold"] < 1 or not 0 <= e["overlap"] < 1 or e["window_batch_size"] < 1:
        raise ValueError("Invalid evaluation threshold, overlap, or window batch size")


def save_config(config, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

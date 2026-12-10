"""Atomic outputs and JSON-safe handling of undefined metrics."""

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(value, path):
    _atomic_write(
        path, lambda f: f.write(json.dumps(json_safe(value), indent=2, allow_nan=False).encode())
    )


def atomic_checkpoint(value, path):
    _atomic_write(path, lambda f: torch.save(value, f))


def _atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            name = f.name
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if name and Path(name).exists():
            Path(name).unlink()

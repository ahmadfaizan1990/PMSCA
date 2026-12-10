"""Summarize fold metrics without averaging away undefined HD95 failures."""

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401

from src.evaluation.metrics import overlap_metrics
from src.utils.io import atomic_json


def summarize(paths):
    if len(paths) < 2 or len({str(Path(p).resolve()) for p in paths}) != len(paths):
        raise ValueError("Supply at least two distinct fold-metric files")
    values = []
    for path in paths:
        with Path(path).open() as f:
            values.append(json.load(f))
    protocols = {v.get("protocol", "unspecified") for v in values}
    if len(protocols) != 1:
        raise ValueError("Cannot combine patch and volume evaluation protocols")
    result = {"folds": len(values), "protocol": protocols.pop(), "sources": [str(p) for p in paths]}
    for key in ("dice", "iou", "hd95_mm"):
        available = [v.get(key) for v in values]
        missing = sum(v is None or not np.isfinite(v) for v in available)
        result[key] = {
            "mean": None if missing else float(np.mean(available)),
            "sample_std": None if missing else float(np.std(available, ddof=1)),
            "undefined_folds": missing,
        }
    counts = {key: sum(v[key] for v in values) for key in ("tp", "fp", "fn", "tn")}
    result["pooled_over_all_folds"] = {**counts, **overlap_metrics(**counts)}
    result["hd95_infinite_cases"] = sum(v.get("hd95_infinite_cases", 0) for v in values)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = summarize(args.metrics)
    atomic_json(result, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

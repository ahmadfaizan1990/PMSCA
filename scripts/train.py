"""Train PMSCA with patient-separated train/validation manifests."""

import argparse

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401

from src.training.trainer import Trainer
from src.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--resume")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    Trainer(load_config(args.config, args.set)).fit(args.resume)


if __name__ == "__main__":
    main()

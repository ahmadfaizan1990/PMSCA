"""Prepare labelled CT cases; see docs/data.md for the raw manifest schema."""

import argparse
import json

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401

from src.data.preprocess import prepare_dataset
from src.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--save-volumes", action="store_true", help="Also save full 0.5-mm CT/label volumes"
    )
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    result = prepare_dataset(
        args.manifest, args.output, load_config(args.config, args.set), args.save_volumes
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

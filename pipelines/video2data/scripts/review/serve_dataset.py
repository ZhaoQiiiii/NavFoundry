"""Serve one managed dataset package for review on loopback only."""
import argparse
import json
from pathlib import Path

from video2data.core.web.backend.dataset_review import serve_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description="Serve a managed dataset review package.")
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=18140)
    args = parser.parse_args(argv)
    try:
        serve_dataset(args.dataset_dir, args.port)
    except (OSError, ValueError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

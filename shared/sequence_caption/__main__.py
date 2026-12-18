"""CLI for generating and validating sequence caption sidecars."""

import argparse
import json
import sys
from pathlib import Path

from .api import (
    existing_caption_satisfies,
    generate_dataset_captions,
    generate_sequence_caption,
    sequence_id_for,
    validate_dataset_captions,
    validate_sequence_directories,
)
from .schema import reject_caption_json_constant
from .vlm import resolve_api_key, validate_vlm_config


def add_target_arguments(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset-dir", help="dataset root to process")
    group.add_argument("--sequence-dir", help="single sequence directory")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m shared.sequence_caption",
        description="Generate and validate sequence captions.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate_parser = subparsers.add_parser(
        "generate", help="generate caption.json sidecars")
    add_target_arguments(generate_parser)
    generate_parser.add_argument(
        "--force", action="store_true", help="overwrite existing captions")
    generate_parser.add_argument(
        "--vlm-config", required=True,
        help="path to VLM JSON config")
    validate_parser = subparsers.add_parser(
        "validate", help="validate caption.json sidecars")
    add_target_arguments(validate_parser)
    return parser


def load_vlm_config(path):
    try:
        text = Path(path).read_text(encoding="utf-8")
        config = json.loads(
            text, parse_constant=reject_caption_json_constant)
    except (OSError, ValueError) as exc:
        raise ValueError("invalid_vlm_config: %s" % exc) from exc
    validate_vlm_config(config)
    resolve_api_key(config)
    return config


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False))


def run_generate(args, vlm_config):
    if args.dataset_dir:
        rows = generate_dataset_captions(
            args.dataset_dir, vlm_config=vlm_config, force=args.force)
    else:
        sequence_dir = Path(args.sequence_dir)
        sequence_id = sequence_id_for(sequence_dir)
        try:
            if not args.force and existing_caption_satisfies(sequence_dir):
                status, error = "skipped", None
            else:
                generate_sequence_caption(
                    sequence_dir, vlm_config=vlm_config, force=args.force)
                status, error = "generated", None
        except Exception as exc:
            status, error = "failed", str(exc)
        rows = [{
            "sequence_id": sequence_id,
            "directory": str(sequence_dir),
            "status": status,
            "error": error,
        }]
    counts = {
        "generated": sum(row["status"] == "generated" for row in rows),
        "skipped": sum(row["status"] == "skipped" for row in rows),
        "failed": sum(row["status"] == "failed" for row in rows),
    }
    emit({"counts": counts, "rows": rows})
    return 1 if counts["failed"] else 0


def run_validate(args):
    if args.dataset_dir:
        result = validate_dataset_captions(args.dataset_dir)
    else:
        result = validate_sequence_directories(
            [Path(args.sequence_dir)])
    emit(result)
    return 0 if result["passed"] else 1


def main(argv=None):
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 2
    try:
        if args.command == "generate":
            vlm_config = load_vlm_config(args.vlm_config)
            return run_generate(args, vlm_config)
        return run_validate(args)
    except (ValueError, OSError) as exc:
        emit({"error": str(exc)})
        return 2


if __name__ == "__main__":
    sys.exit(main())

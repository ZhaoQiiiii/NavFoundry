"""Pure export/verify CLI for a completed managed run or package."""
import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

from video2data.common.storage.local import read_json, safe_child
from video2data.configs.run_config import (
    export_config,
    load_run_config,
    read_config,
    validate_sequence_export_policy,
)
from video2data.tasks.conversion.dataset_export.sequence_bundle import (
    export_sequence_dataset,
)
from video2data.tasks.evaluation.manifest_validate.sequence_bundle import (
    verify_sequence_dataset,
)
from video2data.workflows.web_video_to_dataset.dataset_bundle import (
    managed_exit_code,
    managed_run_snapshot,
)


def review_resources():
    from video2data.web.backend.resources import asset_path, page_path
    return {"index_template": page_path("dataset_index.html"),
            "review_template": page_path("dataset_review.html"),
            "assets": {
                "dataset_index.js": asset_path("dataset_index.js"),
                "dataset_review.js": asset_path("dataset_review.js"),
                "dataset_review.css": asset_path("dataset_review.css"),
            }}


def export_run(processing_root, run_id, output_root, config):
    config = validate_sequence_export_policy(config)
    if not re.fullmatch(r"[0-9a-fA-F-]{36}", str(run_id)):
        raise ValueError("invalid_run_id")
    runs_root = Path(processing_root) / "runs"
    run = safe_child(runs_root, str(run_id))
    runtime_config = read_json(run / "config.json")
    state_path = run / "state.json"
    state = read_json(state_path) if state_path.is_file() else {}
    if state.get("execution") == "interrupted" or state.get("failed_stage"):
        raise ValueError("run_not_successful")
    verification_path = run / "reports/verification.json"
    if not verification_path.is_file():
        raise ValueError("run_verification_missing")
    verification = read_json(verification_path)
    if (verification.get("cpu_processing_passed") is not True
            or verification.get("blocked_stages")):
        raise ValueError("run_not_verified")
    if not (run / "publication.json").is_file():
        raise ValueError("run_publication_missing")
    identity = read_json(run / "identity.json")
    workflow = SimpleNamespace(run=run, config=runtime_config, id=str(run_id),
                               code_hash=identity["code_sha256"])
    snapshot = managed_run_snapshot(workflow, verification, config)
    return export_sequence_dataset(snapshot, Path(output_root), config,
                                   review_resources())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export or verify a managed dataset.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--processing-root", required=True)
    export.add_argument("--run-id", required=True)
    export.add_argument("--output-root")
    export.add_argument("--config")
    export.add_argument("--run-config")
    export.add_argument("--config-overlay", "--overlay", dest="config_overlays",
                        action="append", default=[])
    verify = subparsers.add_parser("verify")
    verify.add_argument("--dataset-dir", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            result = verify_sequence_dataset(Path(args.dataset_dir))
            print(json.dumps(result, ensure_ascii=False, default=str))
            return 0 if result["passed"] else 2
        if args.config and args.run_config:
            raise ValueError("config_and_run_config_are_mutually_exclusive")
        if not args.config and not args.run_config:
            raise ValueError("config_or_run_config_required")
        if args.run_config:
            run_config = load_run_config(args.run_config, args.config_overlays)
            config = export_config(run_config)
            output_root = (Path(args.output_root) if args.output_root
                           else Path(run_config["run"]["output_root"]))
        else:
            if not args.output_root:
                raise ValueError("output_root_required")
            config = read_config(args.config)
            output_root = Path(args.output_root)
        result = export_run(args.processing_root, args.run_id,
                            output_root, config)
        print(json.dumps(result, ensure_ascii=False, default=str))
        return managed_exit_code(result)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

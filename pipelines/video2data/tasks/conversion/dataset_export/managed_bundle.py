"""Atomic managed dataset export.

Assemble training/reports/review in a staging directory, validate the complete
package, then rename it to ``dataset_<id>``. Identical verified packages are
reused; corrupt existing packages are never silently overwritten.
"""
import shutil
import uuid
from pathlib import Path

from video2data.common.storage.local import atomic_json, inventory, read_json, safe_child, sha256
from video2data.tasks.conversion.dataset_export.managed_bundle_contract import (
    MANAGED_SCHEMA_VERSION,
    build_dataset_identity,
    validate_managed_manifest,
)
from video2data.tasks.conversion.dataset_export.phase1_dataset import (
    write_phase1_training,
)
from video2data.tasks.conversion.dataset_export.sequence_bundle import (
    export_sequence_dataset,
)
from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
    write_managed_reports,
)
from video2data.tasks.evaluation.manifest_validate.managed_bundle import (
    verify_managed_dataset,
)

EXCLUDED_INVENTORY = {"manifest.json", "review/decisions.jsonl", "review/.review.lock"}


def _copy_review_resources(staging_root, review_resources):
    if not isinstance(review_resources, dict) or "review/index.html" not in review_resources:
        raise ValueError("review_index_required")
    for relative, source in sorted(review_resources.items()):
        if not relative.startswith("review/"):
            raise ValueError("invalid_review_resource_path")
        destination = safe_child(staging_root, relative)
        source = Path(source)
        if not source.is_file():
            raise ValueError("review_resource_missing")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)


def _manifest(staging_root, run_snapshot, training_result, reports_result):
    files = [row for row in inventory(staging_root)
             if not row["path"].startswith("training/")
             and row["path"] not in EXCLUDED_INVENTORY]
    stage_paths = sorted(path for path in reports_result["reports"].values()
                         if path.startswith("reports/stages/"))
    asset_paths = sorted(row["path"] for row in files
                         if row["path"].startswith("review/assets/"))
    counts = training_result["counts"]
    return {
        "schema_version": MANAGED_SCHEMA_VERSION,
        "dataset_id": training_result["manifest"]["dataset_id"],
        "profile": MANAGED_SCHEMA_VERSION,
        "training_eligible": False,
        "artifact_complete": True,
        "processing_complete": bool(run_snapshot.get("processing_complete", True)),
        "training_candidate_available": bool(counts["samples"] > 0),
        "batch": run_snapshot["batch"],
        "training": {"manifest": "training/dataset.json",
                     "manifest_sha256": training_result["manifest_sha256"],
                     "clips": counts["clips"], "samples": counts["samples"]},
        "reports": {"summary": "reports/summary.json", "stages": stage_paths},
        "review": {"index": "review/index.html", "assets": asset_paths,
                   "decisions": "review/decisions.jsonl"},
        "counts": {"inputs": counts["inputs"], "clips": counts["clips"],
                   "samples": counts["samples"]},
        "files": files,
    }


def _result(target, manifest, counts, status):
    return {"ok": True, "dataset_id": manifest["dataset_id"],
            "dataset_dir": str(target), "profile": MANAGED_SCHEMA_VERSION,
            "data_format": "phase1-v1",
            "status": status, "training_eligible": False,
            "artifact_complete": manifest["artifact_complete"],
            "processing_complete": manifest["processing_complete"],
            "training_candidate_available": manifest["training_candidate_available"],
            "counts": counts, "errors": []}


def export_managed_dataset(run_snapshot, output_root, policy, review_resources):
    """Dispatch by data_format; phase1-v1 remains the byte-compatible default."""
    policy = dict(policy or {})
    data_format = policy.get("data_format", "phase1-v1")
    if data_format == "sequence-v1":
        return export_sequence_dataset(run_snapshot, output_root, policy,
                                       review_resources)
    if data_format != "phase1-v1":
        raise ValueError("unknown_data_format")
    policy.pop("data_format", None)
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    identity = build_dataset_identity(run_snapshot.get("batch") or {}, policy or {})
    dataset_id = identity["dataset_id"]
    target = output_root / dataset_id
    if target.exists():
        verification = verify_managed_dataset(target)
        manifest = read_json(target / "manifest.json")
        if not verification["passed"] or manifest.get("dataset_id") != dataset_id:
            raise ValueError("managed_bundle_corrupt: "
                             + "; ".join(verification["errors"][:3]))
        return _result(target, manifest, manifest["counts"], "reused")
    staging = output_root / (".staging-" + uuid.uuid4().hex)
    staging.mkdir()
    try:
        training_policy = dict(policy or {}, dataset_id=dataset_id,
                               models=(run_snapshot.get("batch") or {}).get("models") or {})
        training_result = write_phase1_training(
            staging, run_snapshot.get("sources") or [],
            run_snapshot.get("clips") or [], training_policy)
        reports_snapshot = dict(run_snapshot.get("reports") or {})
        reports_snapshot["sampling"] = training_result.get("sampling") or {}
        reports_result = write_managed_reports(
            staging, reports_snapshot, training_result["manifest"], policy or {})
        _copy_review_resources(staging, review_resources)
        decisions = staging / "review/decisions.jsonl"
        decisions.parent.mkdir(parents=True, exist_ok=True)
        decisions.write_text("")
        manifest = _manifest(staging, run_snapshot, training_result, reports_result)
        validate_managed_manifest(manifest)
        atomic_json(staging / "manifest.json", manifest)
        verification = verify_managed_dataset(staging)
        if not verification["passed"]:
            raise ValueError("managed_bundle_verification_failed: "
                             + "; ".join(verification["errors"][:3]))
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return _result(target, manifest, training_result["counts"], "created")

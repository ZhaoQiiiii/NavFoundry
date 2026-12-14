"""Atomic sequence-v1 dataset export.

Assemble sequences/reports/review in staging, write the index with its dataset
identity, validate the complete package, then rename it to ``dataset_<id>``.
Identical verified packages are reused; corrupt existing packages are never
silently overwritten. A zero-sequence batch still publishes its diagnostics.
"""

import shutil
import uuid
from pathlib import Path

from video2data.common.storage.local import (
    atomic_json,
    inventory,
    read_json,
    safe_child,
    sha256,
)
from video2data.tasks.conversion.dataset_export.sequence_bundle_contract import (
    SEQUENCE_BUNDLE_SCHEMA_VERSION,
    SEQUENCE_DATA_FORMAT,
    SEQUENCES_DIRECTORY,
    SEQUENCE_INDEX_PATH,
    build_sequence_dataset_identity,
    validate_sequence_bundle_manifest,
    validate_sequence_index,
)
from video2data.tasks.conversion.dataset_export.sequence_data import (
    write_sequence_data,
)
from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
    write_sequence_reports,
)
from video2data.tasks.evaluation.manifest_validate.sequence_bundle import (
    verify_sequence_dataset,
)

EXCLUDED_INVENTORY = {"manifest.json", "review/decisions.jsonl",
                      "review/.review.lock"}


def copy_review_resources(staging_root, review_resources):
    if not isinstance(review_resources, dict) \
            or "review/index.html" not in review_resources:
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


def sequence_manifest(staging_root, run_snapshot, index, index_sha256,
                      reports_result):
    files = [row for row in inventory(staging_root)
             if not row["path"].startswith(SEQUENCES_DIRECTORY + "/")
             and row["path"] not in EXCLUDED_INVENTORY]
    stage_paths = sorted(path for path in reports_result["reports"].values()
                         if path.startswith("reports/stages/"))
    asset_paths = sorted(row["path"] for row in files
                         if row["path"].startswith("review/assets/"))
    counts = dict(index["counts"])
    return {
        "schema_version": SEQUENCE_BUNDLE_SCHEMA_VERSION,
        "dataset_id": index["dataset_id"],
        "profile": "zero-foundry",
        "training_eligible": False,
        "artifact_complete": True,
        "processing_complete": bool(
            run_snapshot.get("processing_complete", True)),
        "sequence_available": bool(counts["sequences"] > 0),
        "batch": run_snapshot.get("batch") or {},
        "data": {"kind": "sequence", "manifest": SEQUENCE_INDEX_PATH,
                 "manifest_sha256": index_sha256},
        "reports": {"summary": "reports/summary.json",
                    "stages": stage_paths},
        "review": {"index": "review/index.html", "assets": asset_paths,
                   "decisions": "review/decisions.jsonl"},
        "counts": counts,
        "files": files,
    }


def sequence_result(target, manifest, counts, status):
    return {"ok": True, "dataset_id": manifest["dataset_id"],
            "dataset_dir": str(target),
            "data_format": SEQUENCE_DATA_FORMAT,
            "status": status,
            "training_eligible": False,
            "artifact_complete": manifest["artifact_complete"],
            "processing_complete": manifest["processing_complete"],
            "sequence_available": manifest["sequence_available"],
            "counts": counts, "errors": []}


def export_sequence_dataset(run_snapshot, output_root, policy,
                            review_resources):
    """Publish one frozen sequence package, reusing an identical verified one."""
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    identity = build_sequence_dataset_identity(
        run_snapshot.get("batch") or {}, policy or {})
    dataset_id = identity["dataset_id"]
    target = output_root / dataset_id
    if target.exists():
        verification = verify_sequence_dataset(target)
        manifest = read_json(target / "manifest.json")
        if not verification["passed"] \
                or manifest.get("dataset_id") != dataset_id:
            raise ValueError("sequence_bundle_corrupt: "
                             + "; ".join(verification["errors"][:3]))
        return sequence_result(target, manifest, manifest["counts"], "reused")

    staging = output_root / (".staging-" + uuid.uuid4().hex)
    staging.mkdir()
    try:
        sequence_policy = dict(policy or {}, dataset_id=dataset_id)
        writer_result = write_sequence_data(
            staging, run_snapshot.get("sources") or [],
            run_snapshot.get("clips") or [], sequence_policy)
        index = writer_result["index"]
        index["dataset_id"] = dataset_id
        validate_sequence_index(index)

        reports_snapshot = dict(run_snapshot.get("reports") or {})
        rejected = list(reports_snapshot.get("sequence_rejections") or [])
        rejected += list(writer_result["rejected_sequences"])
        reports_snapshot["sequence_rejections"] = rejected
        reports_result = write_sequence_reports(
            staging, reports_snapshot, index, sequence_policy)

        index_path = staging / SEQUENCE_INDEX_PATH
        atomic_json(index_path, index)
        index_sha256 = sha256(index_path)

        copy_review_resources(staging, review_resources)
        decisions = staging / "review/decisions.jsonl"
        decisions.parent.mkdir(parents=True, exist_ok=True)
        decisions.write_text("")

        manifest = sequence_manifest(staging, run_snapshot, index,
                                    index_sha256, reports_result)
        validate_sequence_bundle_manifest(manifest)
        atomic_json(staging / "manifest.json", manifest)
        verification = verify_sequence_dataset(staging)
        if not verification["passed"]:
            raise ValueError("sequence_bundle_verification_failed: "
                             + "; ".join(verification["errors"][:3]))
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return sequence_result(target, manifest, index["counts"], "created")

"""Atomic source-scoped sequence dataset export (zero-foundry/sequence-dataset).

Sequences, per-source reports/evidence and one self-contained root review page
are staged at package root, bound by the root manifest and the sequence index,
validated independently, then renamed to ``dataset_<id>``. Identical verified
packages are reused; corrupt existing packages are never overwritten.
"""

import shutil
import uuid
from pathlib import Path

from video2data.core.shared.storage.local import (
    atomic_json,
    digest,
    inventory,
    read_json,
    sha256,
)
from video2data.core.profiles.run_config import validate_sequence_export_policy
from video2data.core.shared.contracts.sequence_bundle import (
    SEQUENCE_BUNDLE_SCHEMA_VERSION,
    SEQUENCE_DIRECTORY_PATTERN,
    SEQUENCE_INDEX_PATH,
    SEQUENCE_DATA_FORMAT,
    build_sequence_dataset_identity,
    validate_sequence_bundle_manifest,
    validate_sequence_index,
)
from video2data.core.export.sequence_data import (
    write_sequence_data,
)
from video2data.core.export.reports.source_reports import (
    write_source_reports,
)
from video2data.core.export.review_page import write_review_page
from video2data.core.shared.lineage.package import build_package_lineage
from video2data.core.verify.sequence_bundle import (
    verify_sequence_dataset,
)

EXCLUDED_INVENTORY = {"manifest.json", SEQUENCE_INDEX_PATH}


def attach_source_rows(index, source_results):
    for source in index["sources"]:
        result = source_results[source["video_id"]]
        source.update({
            "source_path": result["source_path"],
            "reports": result["reports"],
            "status": result["status"],
            "origin_name": result["origin_name"],
            "reasons": result["reasons"],
            "counts": result["counts"],
        })


def sequence_manifest(staging_root, run_snapshot, index, index_sha256):
    files = []
    for row in inventory(staging_root):
        path = row["path"]
        if path in EXCLUDED_INVENTORY:
            continue
        if SEQUENCE_DIRECTORY_PATTERN.match(path):
            continue
        files.append(row)
    counts = dict(index["counts"])
    return {
        "schema_version": SEQUENCE_BUNDLE_SCHEMA_VERSION,
        "dataset_id": index["dataset_id"],
        "profile": "zero-foundry",
        "training_eligible": False,
        "artifact_complete": True,
        "processing_complete": bool(
            run_snapshot.get("processing_complete", False)),
        "sequence_available": bool(counts["sequences"] > 0),
        "batch": run_snapshot.get("batch") or {},
        "data": {"kind": "sequence", "manifest": SEQUENCE_INDEX_PATH,
                 "manifest_sha256": index_sha256},
        "reports": {"summary": "reports/summary.json",
                    "duplicates": "reports/duplicates.json"},
        "review": {"index": "index.html"},
        "counts": counts,
        "files": files,
    }


def sequence_result(target, manifest, counts, status):
    manifest_path = Path(target) / "manifest.json"
    return {"ok": True, "dataset_id": manifest["dataset_id"],
            "dataset_dir": str(target),
            "manifest_uri": manifest_path.as_uri(),
            "manifest_sha256": sha256(manifest_path),
            "data_format": SEQUENCE_DATA_FORMAT,
            "status": status,
            "training_eligible": False,
            "artifact_complete": manifest["artifact_complete"],
            "processing_complete": manifest["processing_complete"],
            "sequence_available": manifest["sequence_available"],
            "counts": counts, "errors": []}


def snapshot_content_sha256(snapshot):
    """Stable digest of the exported sequence content, excluding run timing."""
    def clip_row(clip):
        return [clip.get("sequence_id"), clip.get("video_id"),
                clip.get("source_frame_range"),
                clip.get("analysis_window_id"),
                clip.get("coordinate_domain"), clip.get("scale_status"),
                clip.get("record_color"),
                clip.get("intrinsics") is not None,
                clip.get("start_reason"), clip.get("end_reason")]

    return digest({
        "sources": [[source.get("sample_id"), source.get("sha256"),
                     sorted(source.get("aliases") or [])]
                    for source in snapshot.get("sources") or []],
        "inputs": [[entry.get("sample_id"),
                    (entry.get("source") or {}).get("sha256"),
                    entry.get("status"), entry.get("reasons"),
                    entry.get("stages")]
                   for entry in (snapshot.get("reports") or {}).get(
                       "inputs") or []],
        "clips": [clip_row(clip) for clip in sorted(
            snapshot.get("clips") or [],
            key=lambda row: row.get("sequence_id") or "")],
        "processing_complete": bool(snapshot.get("processing_complete")),
        "sequence_available": bool(snapshot.get("sequence_available")),
    })


def export_sequence_dataset(run_snapshot, output_root, policy):
    """Publish one frozen sequence package, reusing an identical verified one."""
    policy = validate_sequence_export_policy(policy)
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    batch = dict(run_snapshot.get("batch") or {})
    batch.setdefault("content_sha256", snapshot_content_sha256(run_snapshot))
    identity = build_sequence_dataset_identity(batch, policy or {})
    dataset_id = identity["dataset_id"]
    target = output_root / dataset_id
    if target.exists():
        verification = verify_sequence_dataset(target)
        manifest = read_json(target / "manifest.json")
        if (not verification["passed"]
                or manifest.get("schema_version")
                != SEQUENCE_BUNDLE_SCHEMA_VERSION
                or manifest.get("dataset_id") != dataset_id):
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

        reports_snapshot = dict(run_snapshot.get("reports") or {})
        rejected = list(reports_snapshot.get("sequence_rejections") or [])
        rejected += list(writer_result["rejected_sequences"])
        reports_snapshot["sequence_rejections"] = rejected
        reports_result = write_source_reports(
            staging, reports_snapshot, index, sequence_policy)
        attach_source_rows(index, reports_result["sources"])
        validate_sequence_index(index)
        lineage = build_package_lineage(run_snapshot, index)
        atomic_json(staging / "lineage.json", lineage)
        write_review_page(staging, index, run_snapshot)

        index_path = staging / SEQUENCE_INDEX_PATH
        atomic_json(index_path, index)
        index_sha256 = sha256(index_path)

        manifest = sequence_manifest(staging, run_snapshot, index,
                                     index_sha256)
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

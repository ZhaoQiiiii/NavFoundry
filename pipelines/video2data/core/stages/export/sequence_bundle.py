"""Atomic source-scoped sequence dataset export (zero-foundry/sequence-index).

Sequence files and one self-contained root review page are staged at package
root alongside ``dataset.json``, validated independently, then renamed to
``dataset_<id>``. Identical verified packages are reused; corrupt or legacy
existing packages are never overwritten.
"""

import shutil
import uuid
from pathlib import Path

from video2data.core.shared.storage.local import (
    atomic_json,
    digest,
    read_json,
    sha256,
)
from video2data.core.shared.contracts.export_policy import (
    validate_sequence_export_policy,
)
from video2data.core.shared.contracts.sequence_bundle import (
    SEQUENCE_INDEX_PATH,
    SEQUENCE_DATA_FORMAT,
    build_sequence_dataset_identity,
    validate_sequence_index,
)
from video2data.core.shared.contracts.sequence_verification import (
    verify_sequence_dataset,
)
from video2data.core.stages.export.sequence_data import write_sequence_data
from video2data.core.stages.export.review_page import write_review_page


def sequence_result(target, index, counts, status, processing_complete):
    manifest_path = Path(target) / SEQUENCE_INDEX_PATH
    return {"ok": True, "dataset_id": index["dataset_id"],
            "dataset_dir": str(target),
            "manifest_uri": manifest_path.as_uri(),
            "manifest_sha256": sha256(manifest_path),
            "data_format": SEQUENCE_DATA_FORMAT,
            "status": status,
            "training_eligible": False,
            "artifact_complete": True,
            "processing_complete": bool(processing_complete),
            "sequence_available": bool(counts["sequences"] > 0),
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
    processing_complete = bool(run_snapshot.get("processing_complete", False))
    if target.exists():
        verification = verify_sequence_dataset(target)
        index_path = target / SEQUENCE_INDEX_PATH
        if not verification["passed"] or not index_path.is_file():
            raise ValueError("sequence_bundle_corrupt: "
                             + "; ".join(verification["errors"][:3]))
        index = read_json(index_path)
        if index.get("dataset_id") != dataset_id:
            raise ValueError("sequence_bundle_corrupt: dataset_id_mismatch")
        return sequence_result(target, index, index["counts"], "reused",
                               processing_complete)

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
        write_review_page(staging, index, run_snapshot)

        index_path = staging / SEQUENCE_INDEX_PATH
        atomic_json(index_path, index)
        verification = verify_sequence_dataset(staging)
        if not verification["passed"]:
            raise ValueError("sequence_bundle_verification_failed: "
                             + "; ".join(verification["errors"][:3]))
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return sequence_result(target, index, index["counts"], "created",
                           processing_complete)

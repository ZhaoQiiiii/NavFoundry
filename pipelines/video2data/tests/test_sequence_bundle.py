"""Atomic sequence package export and independent verification."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from shared.sequence_data import load_sequence, read_depth_m
from video2data.common.storage.local import atomic_json, digest, read_json, sha256
from video2data.tasks.conversion.dataset_export.sequence_bundle import (
    export_sequence_dataset,
)
from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
    STAGE_ORDER,
)
from video2data.tasks.evaluation.manifest_validate.sequence_bundle import (
    verify_sequence_dataset,
)
from video2data.workflows.web_video_to_dataset.dataset_bundle import (
    managed_exit_code,
)

SHA_A = "a" * 64
POLICY = {"export_color": False}


def sequence_clip(sha=SHA_A, source_indices=(4, 5, 6), scale_status="predicted_metric"):
    indices = np.asarray(source_indices, dtype=np.int64)
    count = len(indices)
    times = indices.astype(np.float64) / 10.0
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = 0.1 * times
    poses[:, 1, 3] = -0.2 * times
    poses[:, 2, 3] = 1.0 + 0.3 * times
    return {
        "video_id": sha,
        "sample_id": "video_1",
        "source_frame_range": [int(indices[0]), int(indices[-1]) + 1],
        "analysis_window_id": "window_1",
        "coordinate_domain": "domain_1",
        "timestamps": times,
        "camera_to_world": poses,
        "source_frame_indices": indices,
        "depth": np.full((count, 4, 5), 2.0, dtype=np.float32),
        "valid": np.ones((count, 4, 5), dtype=bool),
        "scale_status": scale_status,
        "geometry_status": "ok",
        "shot_start": 0,
        "start_reason": "window_start",
        "end_reason": "window_end",
        "time_gap_threshold_seconds": 0.15,
    }


def snapshot(clips, sources=None, processing_complete=True):
    sources = sources or [{"sample_id": "video_1", "path": "/input/a.mp4",
                           "sha256": SHA_A}]
    inputs = [{"sample_id": row["sample_id"],
               "source": {"sha256": row["sha256"],
                          "origin_name": row["sample_id"] + ".mp4"},
               "status": "succeeded", "reasons": [],
               "stages": {name: {"execution": "succeeded"}
                          for name in STAGE_ORDER}}
              for row in sources]
    return {
        "batch": {"batch_id": "batch_1", "inputs_sha256": "b" * 64,
                  "code_sha256": "c" * 64, "failure_state": "none"},
        "sources": sources,
        "clips": clips,
        "processing_complete": processing_complete,
        "reports": {"run_id": "run_1", "elapsed_seconds": 2.0,
                    "inputs": inputs,
                    "stages": {name: {"execution": "succeeded"}
                               for name in STAGE_ORDER},
                    "sampling": {}, "evidence": [],
                    "geometry_rejections": [], "segment_rejections": []},
    }


def review_resources(tmp_path):
    resources = {}
    paths = {
        "index_template": ("dataset_index.html",
                           "<!doctype html><script type=\"application/json\" "
                           "id=\"overview-data\">__OVERVIEW__</script>"),
        "review_template": ("dataset_review.html",
                            "<!doctype html><body data-api-prefix=\""
                            "__API_PREFIX__\"><script src=\"../../assets/"
                            "dataset_review.js\"></script>"),
    }
    for key, (name, content) in paths.items():
        path = tmp_path / "resources" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        resources[key] = path
    resources["assets"] = {}
    for name, content in (
            ("dataset_index.js", "// overview"),
            ("dataset_review.js", "// review"),
            ("dataset_review.css", "/* css */")):
        path = tmp_path / "resources" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        resources["assets"][name] = path
    return resources


def export(tmp_path, payload, policy=None, output=None):
    output = output or (tmp_path / "output")
    result = export_sequence_dataset(
        payload, output, policy or POLICY, review_resources(tmp_path))
    return output, result


def first_sequence(bundle):
    index = read_json(bundle / "dataset.json")
    return bundle / index["sequences"][0]["relative_path"]


def test_sequence_bundle_publishes_only_after_validation(tmp_path, monkeypatch):
    broken = sequence_clip()
    del broken["depth"]
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="clip_depth_invalid"):
        export(tmp_path, snapshot([broken]), output=output)
    assert not [path for path in output.glob("dataset_*") if path.is_dir()]
    assert not list(output.glob(".staging-*"))

    import video2data.tasks.conversion.dataset_export.sequence_bundle as module

    monkeypatch.setattr(
        module, "verify_sequence_dataset",
        lambda bundle_dir: {"passed": False, "errors": ["injected failure"]})
    with pytest.raises(ValueError, match="sequence_bundle_verification_failed"):
        export(tmp_path, snapshot([sequence_clip()]), output=output)
    assert not [path for path in output.glob("dataset_*") if path.is_dir()]
    assert not list(output.glob(".staging-*"))


def test_sequence_bundle_is_move_safe_and_self_contained(tmp_path):
    output, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    assert verify_sequence_dataset(bundle)["passed"] is True

    moved = tmp_path / "relocated" / "dataset"
    moved.parent.mkdir()
    shutil.move(str(bundle), str(moved))
    shutil.rmtree(output)

    verification = verify_sequence_dataset(moved)
    assert verification["passed"] is True
    sequence = load_sequence(first_sequence(moved))
    assert read_depth_m(sequence, [0]).shape == (1, 4, 5)


def test_sequence_bundle_has_no_training_candidate_claim(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    manifest = read_json(Path(result["dataset_dir"]) / "manifest.json")
    assert result["training_eligible"] is False
    assert result["data_format"] == "sequence"
    assert result["sequence_available"] is True
    assert manifest["training_eligible"] is False
    assert "training" not in manifest
    assert "training_candidate_available" not in manifest
    assert manifest["data"]["kind"] == "sequence"
    assert set(manifest["counts"]) == {"inputs", "videos",
                                       "sequences", "frames"}


def test_identical_export_reuses_verified_package(tmp_path):
    output, first = export(tmp_path, snapshot([sequence_clip()]))
    assert first["status"] == "created"
    _, second = export(tmp_path, snapshot([sequence_clip()]), output=output)
    assert second["status"] == "reused"
    assert second["dataset_dir"] == first["dataset_dir"]


def test_corrupt_existing_sequence_bundle_is_rejected(tmp_path):
    output, first = export(tmp_path, snapshot([sequence_clip()]))
    summary = Path(first["dataset_dir"]) / "reports/summary.json"
    summary.write_text("{}\n")

    with pytest.raises(ValueError, match="sequence_bundle_corrupt"):
        export(tmp_path, snapshot([sequence_clip()]), output=output)
    assert summary.read_text() == "{}\n"


def test_extra_file_or_tampered_record_is_rejected(tmp_path):
    _, first = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(first["dataset_dir"])
    (bundle / "stray.bin").write_bytes(b"stray")
    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is False
    assert any("unlisted_file" in error for error in verification["errors"])

    other_output = tmp_path / "other"
    _, second = export(tmp_path, snapshot([sequence_clip()]),
                       output=other_output)
    other = Path(second["dataset_dir"])
    record_path = first_sequence(other) / "record.json"
    record = read_json(record_path)
    record["status"] = "failed"
    atomic_json(record_path, record)
    verification = verify_sequence_dataset(other)
    assert verification["passed"] is False
    assert verification["errors"]


def test_symlink_escape_is_rejected(tmp_path):
    _, first = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(first["dataset_dir"])
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")
    (bundle / "reports/link.bin").symlink_to(outside)
    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is False
    assert any("symlink_not_allowed" in error
               for error in verification["errors"])


def test_zero_sequence_diagnostic_bundle_is_valid(tmp_path):
    _, result = export(
        tmp_path, snapshot([sequence_clip(scale_status="unverified")]))
    assert result["sequence_available"] is False
    assert result["counts"] == {"inputs": 1, "videos": 1,
                                "sequences": 0, "frames": 0}
    bundle = Path(result["dataset_dir"])
    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is True
    assert verification["sequence_available"] is False
    summary = read_json(bundle / "reports/summary.json")
    assert summary["sequence_counts"]["sequences"] == 0
    index = read_json(bundle / "dataset.json")
    source = index["sources"][0]
    sampling = read_json(
        bundle / source["reports"]["stages"][
            source["reports"]["stages"].index(
                "video_%s/reports/stages/sampling.json"
                % source["video_id"])])
    assert sampling["execution"] == "not_executed"
    assert sampling["reason"] == "deferred_to_training"


def test_sequence_manifest_cannot_claim_wrong_counts(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    manifest = read_json(bundle / "manifest.json")
    manifest["counts"]["frames"] += 1
    atomic_json(bundle / "manifest.json", manifest)
    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is False
    assert any("root_counts_mismatch" in error
               for error in verification["errors"])

    corrupt_index = tmp_path / "corrupt_index"
    _, second = export(tmp_path, snapshot([sequence_clip()]),
                       output=corrupt_index)
    second_bundle = Path(second["dataset_dir"])
    index_path = second_bundle / "dataset.json"
    index = read_json(index_path)
    index["counts"]["frames"] += 1
    atomic_json(index_path, index)
    verification = verify_sequence_dataset(second_bundle)
    assert verification["passed"] is False
    assert any("index_digest_mismatch" in error
               for error in verification["errors"])


def test_old_training_manifest_is_explicitly_unsupported(tmp_path, capsys):
    bundle = tmp_path / "old"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(json.dumps({
        "schema_version": "zero-foundry",
        "training": {"manifest": "training/dataset.json"},
        "files": [],
    }), encoding="utf-8")
    (bundle / "training").mkdir()
    (bundle / "training/dataset.json").write_text("{}", encoding="utf-8")

    result = verify_sequence_dataset(bundle)
    assert result["passed"] is False
    assert any("unsupported_dataset_format" in error
               for error in result["errors"])
    assert all("training" not in error for error in result["errors"])

    from video2data.scripts.pipeline.export_managed_dataset import main
    code = main(["verify", "--dataset-dir", str(bundle)])
    assert code == 2
    printed = json.loads(capsys.readouterr().out.strip())
    assert printed["passed"] is False
    assert any("unsupported_dataset_format" in error
               for error in printed["errors"])


def test_unknown_manifest_schema_is_rejected(tmp_path):
    bundle = tmp_path / "unknown"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(
        json.dumps({"schema_version": "other/schema"}), encoding="utf-8")
    result = verify_sequence_dataset(bundle)
    assert result["passed"] is False
    assert any("unknown_manifest_schema" in error
               for error in result["errors"])


def test_omitted_format_exports_sequence(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]),
                       policy={"export_color": False})
    assert result["data_format"] == "sequence"
    bundle = Path(result["dataset_dir"])
    assert (bundle / "dataset.json").is_file()
    assert not (bundle / "training").exists()
    assert not list(bundle.rglob("samples.npz"))


def test_unknown_data_format_is_rejected(tmp_path):
    from video2data.tasks.conversion.dataset_export.sequence_bundle import (
        export_sequence_dataset,
    )

    with pytest.raises(ValueError, match="unsupported_data_format"):
        export_sequence_dataset(
            snapshot([sequence_clip()]), tmp_path / "output",
            dict(POLICY, data_format="sequence-v2"),
            review_resources(tmp_path))
    assert not (tmp_path / "output").exists()


def test_sequence_pure_export_never_calls_models_or_writes_windows(
        tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("model path called")

    monkeypatch.setattr(
        "video2data.workflows.web_video_to_dataset.workflow.Workflow.execute",
        forbidden)

    _, result = export(tmp_path, snapshot([sequence_clip()]))
    assert result["status"] == "created"
    bundle = Path(result["dataset_dir"])
    assert verify_sequence_dataset(bundle)["passed"] is True
    index = read_json(bundle / "dataset.json")
    assert "windows" not in index
    assert "samples" not in index
    for row in index["sequences"]:
        assert set(row["files"]) == {"depth", "trajectory", "timestamps",
                                     "meta", "record"}


def test_sequence_bundle_requires_deferred_reports(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    manifest = read_json(bundle / "manifest.json")
    index = read_json(bundle / "dataset.json")
    source = index["sources"][0]
    directory = "video_" + source["video_id"]
    removed = [directory + "/reports/stages/geometry.json",
               directory + "/reports/stages/sampling.json"]
    source["reports"]["stages"] = [
        path for path in source["reports"]["stages"] if path not in removed]
    atomic_json(bundle / "dataset.json", index)
    manifest["data"]["manifest_sha256"] = sha256(bundle / "dataset.json")
    manifest["files"] = [
        row for row in manifest["files"] if row["path"] not in removed]
    atomic_json(bundle / "manifest.json", manifest)
    for relative in removed:
        (bundle / relative).unlink()

    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is False
    assert any("geometry" in error for error in verification["errors"])
    assert any("sampling" in error for error in verification["errors"])


def test_inventory_has_one_owner_per_file(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    manifest = read_json(bundle / "manifest.json")
    index = read_json(bundle / "dataset.json")
    root_paths = {row["path"] for row in manifest["files"]}
    index_paths = {row["path"] for row in index["files"]}
    assert root_paths.isdisjoint(index_paths)
    assert "dataset.json" not in root_paths | index_paths
    assert "manifest.json" not in root_paths
    assert (bundle / "index.html").is_file()
    assert (bundle / "assets/dataset_index.js").is_file()
    source = index["sources"][0]
    for path in (source["source_path"], source["review_path"],
                 source["reports"]["summary"],
                 *source["reports"]["stages"]):
        assert path in root_paths
    sequence = index["sequences"][0]
    assert set(sequence["files"].values()) <= index_paths
    assert (bundle / sequence["relative_path"]).is_dir()
    assert verify_sequence_dataset(bundle)["passed"] is True


def test_new_layout_never_reuses_old_package_directory(tmp_path):
    from video2data.tasks.conversion.dataset_export.sequence_bundle import (
        snapshot_content_sha256,
    )
    from video2data.tasks.conversion.dataset_export.sequence_bundle_contract import (
        build_sequence_dataset_identity,
    )

    payload = snapshot([sequence_clip()])
    _, result = export(tmp_path, payload)
    batch = dict(payload["batch"],
                 content_sha256=snapshot_content_sha256(payload))
    identity = build_sequence_dataset_identity(batch, POLICY)
    legacy = dict(identity["identity"])
    legacy.pop("source_layout_version")
    legacy_id = "dataset_" + digest(legacy)[:24]
    assert Path(result["dataset_dir"]).name == identity["dataset_id"]
    assert Path(result["dataset_dir"]).name != legacy_id


def test_unknown_source_decision_file_is_not_mutable_exception(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    unknown = "f" * 64
    review = bundle / ("video_" + unknown) / "review"
    review.mkdir(parents=True)
    (review / "decisions.jsonl").write_text("", encoding="utf-8")
    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is False
    assert any("unlisted_file" in error and "decisions.jsonl" in error
               for error in verification["errors"])


def test_bad_duplicates_group_shape_is_rejected(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    duplicates_path = bundle / "reports/duplicates.json"
    atomic_json(duplicates_path,
                {"schema": "zero-foundry/sequence-duplicates-v1",
                 "groups": [{"video_ids": ["not-a-video"]}]})
    manifest = read_json(bundle / "manifest.json")
    for row in manifest["files"]:
        if row["path"] == "reports/duplicates.json":
            row["size"] = duplicates_path.stat().st_size
            row["sha256"] = sha256(duplicates_path)
    atomic_json(bundle / "manifest.json", manifest)
    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is False
    assert any("duplicates_group_invalid" in error
               for error in verification["errors"])


def test_missing_processing_complete_defaults_false(tmp_path):
    payload = snapshot([sequence_clip()])
    payload.pop("processing_complete")
    _, result = export(tmp_path, payload)
    manifest = read_json(Path(result["dataset_dir"]) / "manifest.json")
    assert manifest["processing_complete"] is False
    assert result["processing_complete"] is False


def test_malformed_report_objects_are_rejected_without_crashing(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    index = read_json(bundle / "dataset.json")
    source = index["sources"][0]
    sequence = index["sequences"][0]
    targets = {
        "reports/summary.json": "summary_invalid",
        "reports/duplicates.json": "duplicates_report_invalid",
        source["source_path"]: "source_json_invalid",
        source["reports"]["summary"]: "source_summary_invalid",
        source["reports"]["stages"][0]: "stage_report_invalid",
        sequence["relative_path"] + "/record.json": "record_invalid",
    }
    for relative, expected in targets.items():
        original = (bundle / relative).read_bytes()
        (bundle / relative).write_text("[]\n", encoding="utf-8")
        verification = verify_sequence_dataset(bundle)
        assert verification["passed"] is False
        assert any(expected in error for error in verification["errors"]), (
            relative, verification["errors"])
        (bundle / relative).write_bytes(original)
        assert verify_sequence_dataset(bundle)["passed"] is True


def test_null_duplicates_report_is_rejected_without_crashing(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    (bundle / "reports/duplicates.json").write_text("null\n", encoding="utf-8")
    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is False
    assert any("duplicates_report_invalid" in error
               for error in verification["errors"])


def test_nested_report_shapes_are_rejected_without_crashing(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    index = read_json(bundle / "dataset.json")
    source = index["sources"][0]
    atomic_json(bundle / source["reports"]["summary"],
                {"sequence_counts": ["bad"]})
    atomic_json(bundle / source["reports"]["stages"][0],
                {"execution": "succeeded", "evidence": "bad"})
    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is False
    assert any("source_summary_counts_invalid" in error
               for error in verification["errors"])
    assert any("stage_report_evidence_invalid" in error
               for error in verification["errors"])


def test_non_object_index_is_rejected_without_crashing(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    manifest = read_json(bundle / "manifest.json")
    atomic_json(bundle / "dataset.json", {})
    manifest["data"]["manifest_sha256"] = sha256(bundle / "dataset.json")
    atomic_json(bundle / "manifest.json", manifest)
    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is False
    assert verification["counts"] == {}
    assert any("sequence_index" in error and "invalid" in error
               for error in verification["errors"])


def test_changed_snapshot_does_not_reuse_stale_package(tmp_path):
    output, first = export(tmp_path, snapshot([sequence_clip()]))
    assert first["status"] == "created"
    changed = snapshot([sequence_clip(source_indices=(4, 5))])
    _, second = export(tmp_path, changed, output=output)
    assert second["dataset_id"] != first["dataset_id"]
    assert second["status"] == "created"


def test_source_hash_cache_is_shared_by_rgb_writes(tmp_path, monkeypatch):
    import numpy as np

    from video2data.tasks.conversion.dataset_export import sequence_data

    source_file = tmp_path / "source.mp4"
    source_file.write_bytes(b"source-bytes")
    source = {"path": str(source_file), "sha256": sha256(source_file)}
    calls = []
    real_sha256 = sequence_data.sha256
    monkeypatch.setattr(sequence_data, "sha256",
                        lambda path: calls.append(path) or real_sha256(path))
    monkeypatch.setattr(
        sequence_data, "decode_color_rows",
        lambda *args, **kwargs: np.zeros((1, 2, 2, 3), dtype=np.uint8))
    cache = {}
    sequence_data.write_rgb_atomic(
        tmp_path / "first.npy", source, [0], [0.0], 2, 2, 0.04, cache)
    sequence_data.write_rgb_atomic(
        tmp_path / "second.npy", source, [0], [0.0], 2, 2, 0.04, cache)
    assert len(calls) == 1


def test_sequence_exit_codes(tmp_path):
    _, complete = export(
        tmp_path / "complete", snapshot([sequence_clip()]),
        policy=dict(POLICY, data_format="sequence"))
    assert complete["data_format"] == "sequence"
    assert managed_exit_code(complete) == 0

    _, partial = export(
        tmp_path / "partial",
        snapshot([sequence_clip()], processing_complete=False),
        policy=dict(POLICY, data_format="sequence"))
    assert managed_exit_code(partial) == 1
    assert verify_sequence_dataset(
        Path(partial["dataset_dir"]))["passed"] is True

    _, empty = export(
        tmp_path / "empty",
        snapshot([sequence_clip(scale_status="unverified")]),
        policy=dict(POLICY, data_format="sequence"))
    assert managed_exit_code(empty) == 1

    assert managed_exit_code({"ok": False}) == 2


def test_export_verify_review_and_reader_share_contract(tmp_path):
    from video2data.managed_publication import load_managed_dataset

    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    assert verify_sequence_dataset(bundle)["passed"] is True

    overview = load_managed_dataset(bundle)
    assert overview["data"]["kind"] == "overview"
    scoped = load_managed_dataset(bundle, SHA_A)
    assert scoped["data"]["kind"] == "sequence"
    assert scoped["clips"][0]["sequence_id"].startswith("sequence_")

    sequence = load_sequence(first_sequence(bundle))
    assert sequence["schema"] == "zero-foundry/sequence"
    assert read_depth_m(sequence, [0]).shape == (1, 4, 5)


@pytest.mark.parametrize("schema", [
    "zero-foundry/sequence-dataset-v1",
    "zero-foundry/sequence-dataset-v2",
])
def test_old_sequence_package_format_is_explicitly_unsupported(
        tmp_path, schema):
    from video2data.managed_publication import load_managed_dataset

    bundle = tmp_path / "old"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(
        json.dumps({"schema_version": schema}), encoding="utf-8")
    result = verify_sequence_dataset(bundle)
    assert result["passed"] is False
    assert any("unsupported_dataset_format" in error
               for error in result["errors"])
    with pytest.raises(ValueError, match="unsupported_dataset_format"):
        load_managed_dataset(bundle)


def test_verified_source_sha_caches_unchanged_source(tmp_path, monkeypatch):
    from video2data.tasks.conversion.dataset_export import sequence_data

    source_file = tmp_path / "source.mp4"
    source_file.write_bytes(b"source-bytes")
    source = {"path": str(source_file), "sha256": sha256(source_file)}
    calls = []
    real_sha256 = sequence_data.sha256
    monkeypatch.setattr(sequence_data, "sha256",
                        lambda path: calls.append(path) or real_sha256(path))
    cache = {}
    first = sequence_data.verified_source_sha(source, cache)
    second = sequence_data.verified_source_sha(source, cache)
    assert first == second == source["sha256"]
    assert len(calls) == 1


def test_source_hash_cache_invalidates_on_change(tmp_path, monkeypatch):
    from video2data.tasks.conversion.dataset_export import sequence_data

    source_file = tmp_path / "source.mp4"
    source_file.write_bytes(b"first")
    source = {"path": str(source_file), "sha256": sha256(source_file)}
    calls = []
    real_sha256 = sequence_data.sha256
    monkeypatch.setattr(sequence_data, "sha256",
                        lambda path: calls.append(path) or real_sha256(path))
    cache = {}
    sequence_data.verified_source_sha(source, cache)

    source_file.write_bytes(b"second")
    with pytest.raises(ValueError, match="color_source_hash_mismatch"):
        sequence_data.verified_source_sha(source, cache)

    source["sha256"] = sha256(source_file)
    assert sequence_data.verified_source_sha(source, cache) \
        == source["sha256"]
    assert len(calls) == 3


def test_source_change_during_read_is_rejected(tmp_path, monkeypatch):
    import numpy as np

    from video2data.tasks.conversion.dataset_export import sequence_data

    source_file = tmp_path / "source.mp4"
    source_file.write_bytes(b"first")
    source = {"path": str(source_file), "sha256": sha256(source_file)}

    def tampering_decode(video_path, *args, **kwargs):
        Path(video_path).write_bytes(b"changed-during-read")
        return np.zeros((1, 2, 2, 3), dtype=np.uint8)

    monkeypatch.setattr(sequence_data, "decode_color_rows",
                        tampering_decode)
    with pytest.raises(ValueError, match="color_source_hash_mismatch"):
        sequence_data.write_rgb_atomic(
            tmp_path / "rgb.npy", source, [0], [0.0], 2, 2, 0.04)


def _bundle_for_index_cache(tmp_path):
    from video2data.managed_publication import (
        BUNDLE_CACHE, INDEX_CACHE,
    )
    from video2data.tasks.conversion.dataset_export.sequence_bundle_contract import (
        resolve_sequence_layout,
    )

    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    manifest = read_json(bundle / "manifest.json")
    layout = resolve_sequence_layout(manifest)
    INDEX_CACHE.clear()
    BUNDLE_CACHE.clear()
    return bundle, manifest, layout


def test_load_index_reuses_unchanged_parse(tmp_path, monkeypatch):
    from video2data import managed_publication

    bundle, manifest, layout = _bundle_for_index_cache(tmp_path)
    calls = {"sha256": 0, "read_json": 0, "validate": 0}
    real_sha256 = managed_publication.sha256
    real_read_json = managed_publication.read_json
    real_validate = managed_publication.validate_sequence_index

    monkeypatch.setattr(
        managed_publication, "sha256",
        lambda path: calls.__setitem__(
            "sha256", calls["sha256"] + 1) or real_sha256(path))
    monkeypatch.setattr(
        managed_publication, "read_json",
        lambda path: calls.__setitem__(
            "read_json", calls["read_json"] + 1) or real_read_json(path))
    monkeypatch.setattr(
        managed_publication, "validate_sequence_index",
        lambda payload: calls.__setitem__(
            "validate", calls["validate"] + 1) or real_validate(payload))

    first, _ = managed_publication.load_index(bundle, manifest, layout)
    after_first = dict(calls)
    second, _ = managed_publication.load_index(bundle, manifest, layout)
    assert first == second
    assert calls == after_first
    assert calls == {"sha256": 1, "read_json": 1, "validate": 1}


def test_cached_index_does_not_skip_inventory_check(tmp_path):
    import numpy as np

    from video2data import managed_publication

    bundle, manifest, layout = _bundle_for_index_cache(tmp_path)
    managed_publication.load_index(bundle, manifest, layout)
    index = read_json(bundle / "dataset.json")
    depth_path = bundle / index["sequences"][0]["files"]["depth"]
    depth = np.load(depth_path)
    depth[0, 0, 0] = 9.0
    np.save(depth_path, depth)

    with pytest.raises(ValueError, match="file_integrity_failed"):
        managed_publication.load_index(bundle, manifest, layout)

    other = tmp_path / "other"
    _, result = export(other, snapshot([sequence_clip()]))
    other_bundle = Path(result["dataset_dir"])
    other_manifest = read_json(other_bundle / "manifest.json")
    other_layout = managed_publication.resolve_sequence_layout(
        other_manifest)
    managed_publication.INDEX_CACHE.clear()
    managed_publication.BUNDLE_CACHE.clear()
    managed_publication.load_index(other_bundle, other_manifest, other_layout)
    other_index = read_json(other_bundle / "dataset.json")
    record_path = (other_bundle / other_index["sequences"][0]["files"][
        "record"])
    record_path.unlink()
    with pytest.raises(ValueError, match="bundle_inventory_missing"):
        managed_publication.load_index(
            other_bundle, other_manifest, other_layout)


def test_index_cache_invalidates_on_manifest_change(tmp_path, monkeypatch):
    from video2data import managed_publication

    bundle, manifest, layout = _bundle_for_index_cache(tmp_path)
    calls = {"sha256": 0, "read_json": 0, "validate": 0}
    real_sha256 = managed_publication.sha256
    real_read_json = managed_publication.read_json
    real_validate = managed_publication.validate_sequence_index
    monkeypatch.setattr(
        managed_publication, "sha256",
        lambda path: calls.__setitem__(
            "sha256", calls["sha256"] + 1) or real_sha256(path))
    monkeypatch.setattr(
        managed_publication, "read_json",
        lambda path: calls.__setitem__(
            "read_json", calls["read_json"] + 1) or real_read_json(path))
    monkeypatch.setattr(
        managed_publication, "validate_sequence_index",
        lambda payload: calls.__setitem__(
            "validate", calls["validate"] + 1) or real_validate(payload))

    managed_publication.load_index(bundle, manifest, layout)
    assert calls == {"sha256": 1, "read_json": 1, "validate": 1}
    changed = dict(manifest, batch={"batch_id": "changed"})
    managed_publication.load_index(bundle, changed, layout)
    assert calls == {"sha256": 2, "read_json": 2, "validate": 2}

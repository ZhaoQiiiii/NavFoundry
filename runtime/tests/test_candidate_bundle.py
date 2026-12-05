"""候选数据包导出：共享数据复制、冻结身份、追溯清单与失败语义。"""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from common.storage.local import canonical, digest, read_json, sha256
from drone_pipeline.tasks.conversion.dataset_export.candidate_bundle import (
    export_candidate_bundle,
    exporter_identity,
)
from drone_pipeline.tasks.conversion.dataset_export.candidate_bundle_contract import (
    CANDIDATE_SCHEMA_VERSION,
)
from drone_pipeline.tasks.evaluation.manifest_validate.candidate_bundle import (
    verify_candidate_bundle,
)
from tests.wam_fixtures import (
    add_outputs,
    build,
    derivation_config,
    make_bundle,
    make_two_shot_bundle,
    rewrite_bundle,
    sample_rows,
)


def export_ready(tmp_path, instruction=None, caption=None, config=None):
    bundle, sample_id = make_bundle(tmp_path, instruction=instruction)
    if caption is not None:
        add_outputs(bundle, caption=caption)
    config = config or derivation_config(instruction_verified=instruction is not None)
    built = build(bundle, tmp_path / "derived_root", config)
    return bundle, sample_id, Path(built["derived_dir"])


def bundle_hashes(directory):
    directory = Path(directory)
    return {path.relative_to(directory).as_posix(): sha256(path)
            for path in sorted(directory.rglob("*")) if path.is_file()}


def add_duplicate_segment_sample(bundle):
    samples = sample_rows(bundle)
    base = samples[0]
    clone = json.loads(json.dumps(base))
    clone["sample_id"] = "sample_2"
    clone["register"]["artifact_dir"] = "artifacts/sample_2/register/run"
    clone["segments"]["artifact_dir"] = "artifacts/sample_2/segments/run"
    shutil.copytree(bundle / "artifacts/sample_1/register/run",
                    bundle / "artifacts/sample_2/register/run")
    shutil.copytree(bundle / "artifacts/sample_1/segments/run",
                    bundle / "artifacts/sample_2/segments/run")
    rewrite_bundle(bundle, samples + [clone])
    return "sample_2"


def test_export_preserves_parent_and_copies_frozen_source(tmp_path):
    bundle, sample_id, derived = export_ready(tmp_path, instruction="沿街道向前飞行。")
    before = bundle_hashes(bundle)
    source = tmp_path / "source.mp4"
    assert source.is_file()
    source.unlink()

    result = export_candidate_bundle(bundle, derived, tmp_path / "candidates")

    assert result["ok"] is True
    assert result["training_release_created"] is False
    assert result["schema_version"] == CANDIDATE_SCHEMA_VERSION
    root = Path(result["bundle_dir"])
    raw = sorted((root / "dataset/raw").glob("*.mp4"))
    assert len(raw) == 1
    assert sha256(raw[0]) == before["artifacts/sample_1/register/run/video.mp4"]
    assert bundle_hashes(bundle) == before


def test_duplicate_segment_names_use_sample_namespace(tmp_path):
    bundle, _ = make_bundle(tmp_path)
    add_duplicate_segment_sample(bundle)
    built = build(bundle, tmp_path / "derived_root", derivation_config())

    result = export_candidate_bundle(bundle, Path(built["derived_dir"]), tmp_path / "candidates")

    root = Path(result["bundle_dir"])
    clips = sorted(path.name for path in (root / "dataset/clips").glob("*.mp4"))
    assert clips == ["sample_1_segment_1.mp4", "sample_2_segment_1.mp4"]
    rows = [json.loads(line) for line in
            (root / "dataset/indexes/segments.jsonl").read_text().splitlines()]
    by_sample = {row["sample_id"]: row for row in rows}
    assert by_sample["sample_1"]["video"] == "dataset/clips/sample_1_segment_1.mp4"
    assert by_sample["sample_2"]["video"] == "dataset/clips/sample_2_segment_1.mp4"
    assert len(list((root / "dataset/raw").glob("*.mp4"))) == 1


def test_shared_media_copied_once(tmp_path):
    bundle, _, derived = export_ready(tmp_path)

    result = export_candidate_bundle(bundle, derived, tmp_path / "candidates")

    root = Path(result["bundle_dir"])
    windows = [json.loads(line) for line in
               (root / "dataset/indexes/wam_windows.jsonl").read_text().splitlines()]
    assert len(windows) > 1
    assert len(list((root / "dataset/clips").glob("*.mp4"))) == 1
    assert len(list((root / "dataset/raw").glob("*.mp4"))) == 1
    assert len({window["video"] for window in windows if window.get("video")}) == 1


def test_copy_bytes_and_provenance_hashes_match(tmp_path):
    bundle, sample_id, derived = export_ready(
        tmp_path, instruction="沿街道向前飞行。", caption="街道与路口。")
    parent_manifest_before = sha256(bundle / "dataset_manifest.json")
    derived_manifest_before = sha256(derived / "manifest.json")

    result = export_candidate_bundle(bundle, derived, tmp_path / "candidates")

    root = Path(result["bundle_dir"])
    mapping = {row["path"]: row for row in
               read_json(root / "metadata/path-mapping.json")["files"]}
    caption_path = f"dataset/annotations/captions/{sample_id}_segment_1.json"
    upstream_caption = bundle / "outputs/segment_1/caption.json"
    caption = mapping[caption_path]
    assert caption["transform"] == "copy"
    assert caption["original_sha256"] == sha256(upstream_caption)
    assert (root / caption_path).read_bytes() == upstream_caption.read_bytes()

    evidence_path = "metadata/evidence/outputs/segment_1/caption.json"
    assert mapping[evidence_path]["transform"] == "copy"
    assert (root / evidence_path).read_bytes() == upstream_caption.read_bytes()

    for source_name, target in (("motion_labels.npz", "dataset/labels/camera_motion.npz"),
                                ("goal_labels.npz", "dataset/labels/navigation_goals.npz")):
        row = mapping[target]
        assert row["transform"] == "copy"
        assert row["original_sha256"] == sha256(derived / source_name)
        assert (root / target).read_bytes() == (derived / source_name).read_bytes()

    trajectory_path = next(path for path in mapping if path.startswith("dataset/trajectories/"))
    trajectory = mapping[trajectory_path]
    assert trajectory["transform"] == "generated"
    assert trajectory["original_sha256"] is None
    assert trajectory["sha256"] == sha256(root / trajectory_path)
    geometry = read_json(derived / "geometry_checks.json")["samples"][sample_id]
    domain = next(item for item in geometry["domains"] if item["status"] == "accepted")
    with np.load(root / trajectory_path, allow_pickle=False) as data:
        assert data["source_frame_index"].tolist() == [row["source_frame_index"]
                                                       for row in domain["rows"]]
        assert data["c2w"].tolist() == [row["c2w"] for row in domain["rows"]]

    assert sha256(bundle / "dataset_manifest.json") == parent_manifest_before
    assert sha256(derived / "manifest.json") == derived_manifest_before
    manifest = read_json(root / "dataset/manifest.json")
    disk = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    assert disk == {row["path"] for row in manifest["files"]} | {"dataset/manifest.json"}


def test_idempotent_export_and_corruption_rejected(tmp_path, monkeypatch):
    bundle, _, derived = export_ready(tmp_path)
    first = export_candidate_bundle(bundle, derived, tmp_path / "candidates")
    second = export_candidate_bundle(bundle, derived, tmp_path / "candidates")

    assert first["bundle_id"] == second["bundle_id"]
    assert Path(second["bundle_dir"]) == Path(first["bundle_dir"])
    assert second["created"] is False

    root = Path(first["bundle_dir"])
    readme = root / "README.md"
    pristine = readme.read_bytes()
    readme.write_bytes(pristine + b"tamper")
    with pytest.raises(ValueError, match="candidate_bundle_corrupt"):
        export_candidate_bundle(bundle, derived, tmp_path / "candidates")
    readme.write_bytes(pristine)

    from drone_pipeline.tasks.conversion.dataset_export import candidate_bundle
    real_identity = candidate_bundle.exporter_identity

    def changed_identity():
        identity = real_identity()
        files = [dict(row) for row in identity["code_files"]]
        files[0]["sha256"] = "0" * 64
        files.sort(key=lambda row: row["path"])
        return dict(identity, code_files=files, code_sha256=digest(files))

    monkeypatch.setattr(candidate_bundle, "exporter_identity", changed_identity)
    changed = export_candidate_bundle(bundle, derived, tmp_path / "candidates")
    assert changed["bundle_id"] != first["bundle_id"]


def test_input_output_overlap_rejected(tmp_path):
    bundle, _, derived = export_ready(tmp_path)
    for output in (bundle, bundle / "inside", derived, derived / "inside", tmp_path):
        with pytest.raises(ValueError, match="candidate_output_overlaps_input"):
            export_candidate_bundle(bundle, derived, output)


def test_missing_optional_caption_or_raw_model_output_is_explicit(tmp_path):
    bundle, _, derived = export_ready(tmp_path)

    result = export_candidate_bundle(bundle, derived, tmp_path / "candidates")

    root = Path(result["bundle_dir"])
    assert not (root / "dataset/annotations").exists()
    assert not (root / "metadata/model_outputs").exists()
    assert not (root / "metadata/evidence").exists()
    missing = {(item["kind"], item["reason"]) for item in result["missing"]}
    assert ("caption", "caption_missing") in missing
    assert ("model_outputs", "model_outputs_missing") in missing
    assert read_json(root / "reports/summary.json")["missing"] == result["missing"]


def test_invalid_segment_identifier_is_rejected(tmp_path):
    bundle, _ = make_bundle(tmp_path)
    samples = sample_rows(bundle)
    samples[0]["segments"]["segments"][0]["segment_id"] = "../escape"
    rewrite_bundle(bundle, samples)
    built = build(bundle, tmp_path / "derived_root", derivation_config())

    with pytest.raises(ValueError, match="candidate_invalid_identifier"):
        export_candidate_bundle(bundle, Path(built["derived_dir"]), tmp_path / "candidates")


def test_wam_rows_reference_exact_clip_frames_and_label_rows(tmp_path):
    bundle, sample_id, derived = export_ready(tmp_path)

    result = export_candidate_bundle(bundle, derived, tmp_path / "candidates")

    root = Path(result["bundle_dir"])
    windows = [json.loads(line) for line in
               (root / "dataset/indexes/wam_windows.jsonl").read_text().splitlines()]
    assert windows
    mapping = {row["source_frame_index"]: row for row in
               (json.loads(line) for line in
                (root / "dataset/mappings" / f"{sample_id}_segment_1.jsonl")
                .read_text().splitlines())}
    with np.load(root / "dataset/labels/camera_motion.npz", allow_pickle=False) as labels:
        with np.load(derived / "motion_labels.npz", allow_pickle=False) as upstream:
            for row in windows:
                assert len(row["history"]) == 4
                assert len(row["future"]) == 8
                for item in row["history"] + row["future"]:
                    expected = mapping[item["source_frame_index"]]
                    assert item["local_frame_index"] == expected["segment_frame_index"]
                    assert item["source_pts_seconds"] == expected["source_pts_seconds"]
                    assert item["clip_pts_seconds"] == expected["clip_pts_seconds"]
                reference = row["labels"]
                assert reference["file"] == "dataset/labels/camera_motion.npz"
                expected_rows = [index for index, window_id in enumerate(upstream["window_id"])
                                 if str(window_id) == row["window_id"]]
                assert reference["row_indices"] == expected_rows
                assert len(reference["row_indices"]) == 8
                assert {str(labels["window_id"][index])
                        for index in reference["row_indices"]} == {row["window_id"]}


def test_vla_each_anchor_has_own_observations(tmp_path):
    bundle, sample_id, derived = export_ready(
        tmp_path, instruction="沿街道向前飞行。")

    result = export_candidate_bundle(bundle, derived, tmp_path / "candidates")

    root = Path(result["bundle_dir"])
    tasks = [json.loads(line) for line in
             (root / "dataset/indexes/vla_tasks.jsonl").read_text().splitlines()]
    assert len(tasks) == 1
    task = tasks[0]
    assert task["instruction"] == \
        f"dataset/annotations/instructions/{sample_id}_{task['task_id']}.json"
    instruction = read_json(root / task["instruction"])
    assert instruction["instruction"] == "沿街道向前飞行。"
    assert len(task["observations"]) >= 2
    anchors = set()
    with np.load(root / "dataset/labels/navigation_goals.npz", allow_pickle=False) as goals:
        for observation in task["observations"]:
            assert observation["history"][-1]["source_frame_index"] == \
                observation["anchor_frame_index"]
            indices = observation["goal_labels"]["row_indices"]
            assert indices
            for index in indices:
                assert str(goals["task_id"][index]) == task["task_id"]
                assert int(goals["anchor_frame_index"][index]) == \
                    observation["anchor_frame_index"]
                assert bool(goals["valid"][index])
            anchors.add(observation["anchor_frame_index"])
    assert len(anchors) >= 2


def test_two_domains_are_not_stitched(tmp_path):
    bundle, sample_id = make_two_shot_bundle(tmp_path, instruction="沿街道向前飞行。")
    built = build(bundle, tmp_path / "derived_root",
                  derivation_config(instruction_verified=True))
    derived = Path(built["derived_dir"])

    result = export_candidate_bundle(bundle, derived, tmp_path / "candidates")

    root = Path(result["bundle_dir"])
    segments = {row["segment_id"]: row for row in
                (json.loads(line) for line in
                 (root / "dataset/indexes/segments.jsonl").read_text().splitlines())}
    assert len(segments) == 2
    assert len({row["coordinate_frame_id"] for row in segments.values()}) == 2
    assert len({row["video"] for row in segments.values()}) == 2
    geometry = read_json(derived / "geometry_checks.json")["samples"][sample_id]
    domain_frames = {domain["coordinate_frame_id"]:
                     [row["source_frame_index"] for row in domain["rows"]]
                     for domain in geometry["domains"] if domain["status"] == "accepted"}
    windows = [json.loads(line) for line in
               (root / "dataset/indexes/wam_windows.jsonl").read_text().splitlines()]
    for row in windows:
        frames = [item["source_frame_index"] for item in row["history"] + row["future"]]
        assert set(frames) <= set(domain_frames[row["coordinate_frame_id"]])
        assert segments[row["segment_id"]]["coordinate_frame_id"] == row["coordinate_frame_id"]
        assert row["video"] == segments[row["segment_id"]]["video"]
    tasks = [json.loads(line) for line in
             (root / "dataset/indexes/vla_tasks.jsonl").read_text().splitlines()]
    assert len(tasks) == 2
    with np.load(root / "dataset/labels/navigation_goals.npz", allow_pickle=False) as goals:
        for task in tasks:
            for observation in task["observations"]:
                frames = [item["source_frame_index"] for item in observation["history"]]
                assert set(frames) <= set(domain_frames[task["coordinate_frame_id"]])
                assert segments[observation["segment_id"]]["coordinate_frame_id"] == \
                    task["coordinate_frame_id"]
                for index in observation["goal_labels"]["row_indices"]:
                    assert str(goals["coordinate_frame_id"][index]) == \
                        task["coordinate_frame_id"]
                    assert int(goals["goal_frame_index"][index]) in \
                        set(domain_frames[task["coordinate_frame_id"]])


def test_unmappable_candidates_are_reported_without_reanchoring(tmp_path):
    bundle, sample_id = make_bundle(tmp_path)
    samples = sample_rows(bundle)
    sample = samples[0]
    mapping_relative = (sample["segments"]["artifact_dir"] + "/"
                        + sample["segments"]["segments"][0]["mapping"])
    mapping_path = bundle / mapping_relative
    rows = [json.loads(line) for line in mapping_path.read_text().splitlines() if line.strip()]
    mapping_path.write_bytes(b"".join(canonical(row) + b"\n" for row in rows
                                      if row["source_frame_index"] != 3))
    rewrite_bundle(bundle, samples)
    built = build(bundle, tmp_path / "derived_root", derivation_config())
    derived = Path(built["derived_dir"])

    result = export_candidate_bundle(bundle, derived, tmp_path / "candidates")

    root = Path(result["bundle_dir"])
    assert (root / "dataset/labels/camera_motion.npz").read_bytes() == \
        (derived / "motion_labels.npz").read_bytes()
    windows = [json.loads(line) for line in
               (root / "dataset/indexes/wam_windows.jsonl").read_text().splitlines()]
    assert 3 not in {item["source_frame_index"] for row in windows
                     for item in row["history"] + row["future"]}
    upstream = [json.loads(line) for line in
                (derived / "windows.jsonl").read_text().splitlines()]
    blocked = {window["window_id"] for window in upstream
               if 3 in window["history_frame_indices"] + window["future_frame_indices"]}
    assert blocked
    assert {row["window_id"] for row in windows} == \
        {window["window_id"] for window in upstream} - blocked
    summary = read_json(root / "reports/summary.json")
    assert summary["counts"]["wam_windows"] == len(windows)
    assert summary["counts"]["wam_window_candidates"] == len(upstream)
    assert {(item["window_id"], item["reason"]) for item in summary["skipped_items"]
            if item["kind"] == "wam_window"} == \
        {(window_id, "frame_mapping_failed") for window_id in blocked}


def test_exporter_runs_independent_verification_before_freeze(tmp_path, monkeypatch):
    bundle, _, derived = export_ready(tmp_path)
    from drone_pipeline.tasks.conversion.dataset_export import candidate_bundle

    monkeypatch.setattr(candidate_bundle, "verify_candidate_bundle",
                        lambda root: {"passed": False, "errors": ["fixture_invalid"]})
    with pytest.raises(ValueError, match="candidate_bundle_verification_failed"):
        candidate_bundle.export_candidate_bundle(bundle, derived, tmp_path / "candidates")
    bundles = tmp_path / "candidates" / "candidate_bundles"
    assert not bundles.exists() or not list(bundles.glob("candidate_*"))


def test_reuse_rejects_package_from_other_inputs(tmp_path):
    bundle_a, _, derived_a = export_ready(tmp_path / "a")
    first = export_candidate_bundle(bundle_a, derived_a, tmp_path / "a/candidates")
    bundle_b, _, derived_b = export_ready(tmp_path / "b", caption="另一段描述。")
    second = export_candidate_bundle(bundle_b, derived_b, tmp_path / "b/candidates")
    assert first["bundle_id"] != second["bundle_id"]

    target_b = Path(second["bundle_dir"])
    shutil.rmtree(target_b)
    shutil.copytree(Path(first["bundle_dir"]), target_b)
    with pytest.raises(ValueError, match="candidate_bundle_corrupt"):
        export_candidate_bundle(bundle_b, derived_b, tmp_path / "b/candidates")


def test_reuse_rejects_semantically_tampered_package(tmp_path):
    bundle, _, derived = export_ready(tmp_path)
    first = export_candidate_bundle(bundle, derived, tmp_path / "candidates")
    root = Path(first["bundle_dir"])
    index = root / "dataset/indexes/wam_windows.jsonl"
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    rows[0]["labels"]["row_indices"] = [999999]
    index.write_bytes(b"".join(canonical(row) + b"\n" for row in rows))
    manifest = read_json(root / "dataset/manifest.json")
    for row in manifest["files"]:
        if row["path"] == "dataset/indexes/wam_windows.jsonl":
            row["size"] = index.stat().st_size
            row["sha256"] = sha256(index)
    (root / "dataset/manifest.json").write_bytes(canonical(manifest) + b"\n")

    with pytest.raises(ValueError, match="candidate_bundle_corrupt"):
        export_candidate_bundle(bundle, derived, tmp_path / "candidates")


def test_segment_declares_coordinate_frame_and_keeps_geometry_evidence(tmp_path):
    bundle, sample_id, derived = export_ready(tmp_path)
    result = export_candidate_bundle(bundle, derived, tmp_path / "candidates")
    root = Path(result["bundle_dir"])
    segment = json.loads((root / "dataset/indexes/segments.jsonl").read_text().splitlines()[0])
    frame = segment["coordinate_frame"]
    assert frame["coordinate_frame_id"] == segment["coordinate_frame_id"]
    assert frame["camera_axes"]
    assert frame["pose_format"]
    assert frame["intrinsics_units"] in {"pixels", "normalized_by_source_width_height"}
    assert frame["frame_range"] == [0, 19]
    provenance = root / "metadata/provenance/geometry_checks.json"
    assert provenance.read_bytes() == (derived / "geometry_checks.json").read_bytes()


def test_exporter_and_derivation_identities_include_shared_mapping():
    from drone_pipeline.tasks.conversion.dataset_export.wam_dataset import _code_identity

    shared = "drone_pipeline/tasks/conversion/dataset_export/media_bundle.py"
    identity = exporter_identity()
    paths = {row["path"] for row in identity["code_files"]}
    assert shared in paths
    assert identity["code_sha256"] == digest(
        sorted(identity["code_files"], key=lambda row: row["path"]))
    files = _code_identity()["files"]
    assert shared in {row["path"] for row in files}


def test_unknown_intrinsics_units_are_declared_not_rejected(tmp_path):
    bundle, sample_id = make_bundle(tmp_path)
    samples = sample_rows(bundle)
    samples[0]["source_pose"].pop("intrinsics_units")
    rewrite_bundle(bundle, samples)
    built = build(bundle, tmp_path / "derived_root", derivation_config())

    result = export_candidate_bundle(bundle, Path(built["derived_dir"]),
                                     tmp_path / "candidates")

    root = Path(result["bundle_dir"])
    segment = json.loads((root / "dataset/indexes/segments.jsonl").read_text().splitlines()[0])
    frame = segment["coordinate_frame"]
    assert frame["intrinsics_units"] is None
    assert "intrinsics_units_unknown" in frame["missing"]
    assert verify_candidate_bundle(root)["passed"] is True

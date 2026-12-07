"""候选包独立验签与离线读取：搬迁、篡改检出与旧 loader 边界。"""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from video2data.common.storage.local import canonical, read_json, sha256
from video2data.tasks.conversion.dataset_export.candidate_bundle import (
    export_candidate_bundle,
)
from video2data.tasks.conversion.dataset_export.candidate_reader import (
    load_candidate_task,
    load_candidate_window,
)
from video2data.tasks.conversion.dataset_export.wam_dataset import (
    load_navigation_sample,
    load_wam_window,
)
from video2data.tasks.evaluation.manifest_validate.candidate_bundle import (
    verify_candidate_bundle,
)
from video2data.tests.wam_fixtures import (
    add_outputs,
    build,
    derivation_config,
    make_bundle,
    rewrite_bundle,
    sample_rows,
    split_two_shot_segments,
)


def export_ready(tmp_path, instruction=None, caption=None, wam_policy=None):
    bundle, sample_id = make_bundle(tmp_path, instruction=instruction)
    if caption is not None:
        add_outputs(bundle, caption=caption)
    config = derivation_config(instruction_verified=instruction is not None)
    if wam_policy is not None:
        config["policy"]["wam"] = dict(wam_policy)
    built = build(bundle, tmp_path / "derived_root", config)
    result = export_candidate_bundle(bundle, Path(built["derived_dir"]),
                                     tmp_path / "candidates")
    return bundle, sample_id, Path(result["bundle_dir"])


def mutate_index(root, relative, mutator):
    path = root / relative
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    mutator(rows)
    path.write_bytes(b"".join(canonical(row) + b"\n" for row in rows))
    manifest = read_json(root / "dataset/manifest.json")
    for row in manifest["files"]:
        if row["path"] == relative:
            row["size"] = path.stat().st_size
            row["sha256"] = sha256(path)
    (root / "dataset/manifest.json").write_bytes(canonical(manifest) + b"\n")


def mutate_npz(root, relative, mutator):
    path = root / relative
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    mutator(arrays)
    np.savez_compressed(path, **arrays)
    manifest = read_json(root / "dataset/manifest.json")
    for row in manifest["files"]:
        if row["path"] == relative:
            row["size"] = path.stat().st_size
            row["sha256"] = sha256(path)
    (root / "dataset/manifest.json").write_bytes(canonical(manifest) + b"\n")


def test_move_bundle_and_hide_all_upstream_inputs(tmp_path):
    bundle, sample_id, root = export_ready(tmp_path)
    moved = tmp_path / "moved" / "candidate"
    moved.parent.mkdir()
    shutil.move(str(root), str(moved))
    shutil.move(str(tmp_path / "parent"), str(tmp_path / "hidden_parent"))
    shutil.move(str(tmp_path / "derived_root"), str(tmp_path / "hidden_derived"))
    shutil.move(str(tmp_path / "source.mp4"), str(tmp_path / "hidden_source.mp4"))

    windows = [json.loads(line) for line in
               (moved / "dataset/indexes/wam_windows.jsonl").read_text().splitlines()]
    assert windows
    for row in (windows[0], windows[-1]):
        loaded = load_candidate_window(moved, row["window_id"])
        assert loaded["bundle_kind"] == "candidate"
        assert loaded["training_eligible"] is False
        assert len(loaded["history_frames"]) == len(row["history"])
        assert len(loaded["future_frames"]) == len(row["future"])
        assert len(loaded["labels"]) == len(row["labels"]["row_indices"])

    tasks = [json.loads(line) for line in
             (moved / "dataset/indexes/vla_tasks.jsonl").read_text().splitlines()]
    assert tasks
    loaded_task = load_candidate_task(moved, tasks[0]["task_id"])
    assert loaded_task["bundle_kind"] == "candidate"
    assert loaded_task["training_eligible"] is False
    assert loaded_task["observations"]
    observation = loaded_task["observations"][0]
    assert observation["history_frames"]
    assert observation["history_frame_indices"][-1] == observation["anchor_frame_index"]
    assert observation["goals"]


def test_verifier_rejects_tampering_and_wrong_index_links(tmp_path):
    bundle, sample_id, root = export_ready(
        tmp_path, instruction="沿街道向前飞行。", caption="街道与路口。")
    clean = verify_candidate_bundle(root)
    assert clean["passed"] is True
    assert clean["checked_files"] == len(read_json(root / "dataset/manifest.json")["files"])
    assert clean["checked_windows"] > 0
    assert clean["checked_observations"] > 0

    def case(name):
        target = tmp_path / name
        shutil.copytree(root, target)
        return target

    target = case("caption_tampered")
    caption = next((target / "dataset/annotations/captions").glob("*.json"))
    caption.write_bytes(caption.read_bytes() + b"tamper")
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("file_integrity_failed: "
                                + caption.relative_to(target).as_posix())
               for error in result["errors"])

    target = case("goal_anchor_tampered")
    mutate_index(target, "dataset/indexes/vla_tasks.jsonl",
                 lambda rows: rows[0]["observations"][0].update(anchor_frame_index=999))
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any("goal_anchor_mismatch" in error for error in result["errors"])

    target = case("goal_rows_tampered")
    mutate_index(target, "dataset/indexes/vla_tasks.jsonl",
                 lambda rows: rows[0]["observations"][0]["goal_labels"].update(
                     row_indices=[999999]))
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any("goal_row_out_of_range" in error for error in result["errors"])

    target = case("label_rows_tampered")
    mutate_index(target, "dataset/indexes/wam_windows.jsonl",
                 lambda rows: rows[0]["labels"].update(row_indices=[999999]))
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any("label_row_out_of_range" in error for error in result["errors"])

    target = case("local_frame_tampered")
    mutate_index(target, "dataset/indexes/wam_windows.jsonl",
                 lambda rows: rows[0]["history"][0].update(
                     local_frame_index=rows[0]["history"][0]["local_frame_index"] + 1))
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any("frame_mapping_mismatch" in error for error in result["errors"])

    target = case("coordinate_frame_tampered")
    mutate_index(target, "dataset/indexes/wam_windows.jsonl",
                 lambda rows: rows[0].update(coordinate_frame_id="domain_tampered"))
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any("coordinate_frame_mismatch" in error for error in result["errors"])


@pytest.mark.parametrize(
    ("mutation", "expected_error"),
    [
        ("first_row_only", "label_rows_incomplete"),
        ("drop_last_row", "label_rows_incomplete"),
        ("duplicate_one_row", "label_rows_duplicate"),
    ],
)
def test_verifier_rejects_incomplete_or_duplicate_motion_rows(tmp_path, mutation,
                                                             expected_error):
    _, _, root = export_ready(tmp_path)
    target = tmp_path / mutation
    shutil.copytree(root, target)

    def change(rows):
        indices = rows[0]["labels"]["row_indices"]
        if mutation == "first_row_only":
            rows[0]["labels"]["row_indices"] = indices[:1]
        elif mutation == "drop_last_row":
            rows[0]["labels"]["row_indices"] = indices[:-1]
        else:
            rows[0]["labels"]["row_indices"] = indices[:-1] + [indices[0]]

    mutate_index(target, "dataset/indexes/wam_windows.jsonl", change)
    window_id = json.loads(
        (target / "dataset/indexes/wam_windows.jsonl").read_text().splitlines()[0])["window_id"]
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith(expected_error + ":") and window_id in error
               for error in result["errors"]), result["errors"]


def test_verifier_requires_exact_motion_anchor_and_future_coverage(tmp_path):
    _, _, root = export_ready(tmp_path)

    def case(name):
        target = tmp_path / name
        shutil.copytree(root, target)
        return target

    target = case("anchor_moved")
    mutate_index(target, "dataset/indexes/wam_windows.jsonl",
                 lambda rows: rows[0].update(
                     anchor_frame_index=rows[0]["history_frame_indices"][0]))
    window_id = json.loads(
        (target / "dataset/indexes/wam_windows.jsonl").read_text().splitlines()[0])["window_id"]
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("window_anchor_mismatch:") and window_id in error
               for error in result["errors"]), result["errors"]

    target = case("future_missing_endpoint")
    def drop_future(rows):
        row = rows[0]
        row["future_frame_indices"] = row["future_frame_indices"][:-1]
        row["future"] = row["future"][:-1]
        row["endpoint_frame_index"] = row["future_frame_indices"][-1]

    mutate_index(target, "dataset/indexes/wam_windows.jsonl", drop_future)
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("label_future_coverage_mismatch:") and window_id in error
               for error in result["errors"]), result["errors"]

    target = case("future_duplicate_endpoint")
    def duplicate_future(rows):
        row = rows[0]
        row["future_frame_indices"] = (row["future_frame_indices"][:-1]
                                       + [row["future_frame_indices"][-2]])
        row["future"] = row["future"][:-1] + [row["future"][-2]]
        row["endpoint_frame_index"] = row["future_frame_indices"][-1]

    mutate_index(target, "dataset/indexes/wam_windows.jsonl", duplicate_future)
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("label_future_coverage_mismatch:") and window_id in error
               for error in result["errors"]), result["errors"]


def test_verifier_accepts_configured_window_lengths(tmp_path):
    _, _, root = export_ready(tmp_path, wam_policy={"history_frames": 2, "future_frames": 3})
    result = verify_candidate_bundle(root)
    assert result["passed"] is True, result["errors"]
    windows = [json.loads(line) for line in
               (root / "dataset/indexes/wam_windows.jsonl").read_text().splitlines()]
    assert windows
    for row in windows:
        assert len(row["history_frame_indices"]) == 2
        assert len(row["future_frame_indices"]) == 3
        assert len(row["labels"]["row_indices"]) == 3


@pytest.mark.parametrize(
    "field",
    ["goal_camera", "goal_frame_index", "units", "metric_ready", "sample_id",
     "scale_status", "scale_domain_id"],
)
def test_verifier_rejects_goal_value_npz_mismatch(tmp_path, field):
    _, _, root = export_ready(tmp_path)
    target = tmp_path / ("goal_" + field)
    shutil.copytree(root, target)

    def change(rows):
        task = rows[0]
        observation = task["observations"][1]
        goal = observation["goal"]
        if field == "goal_camera":
            goal["goal_camera"] = [goal["goal_camera"][0] + 100.0,
                                   goal["goal_camera"][1], goal["goal_camera"][2]]
        elif field == "goal_frame_index":
            goal["goal_frame_index"] += 1
        elif field == "metric_ready":
            goal["metric_ready"] = not goal["metric_ready"]
        elif field == "sample_id":
            goal["sample_id"] = "sample_other"
        elif field == "scale_status":
            goal["scale_status"] = "scale_tampered"
        elif field == "scale_domain_id":
            goal["scale_domain_id"] = "scale_domain_tampered"
        else:
            goal["units"] = "m"
        task["goals"][1] = goal

    mutate_index(target, "dataset/indexes/vla_tasks.jsonl", change)
    task = json.loads(
        (target / "dataset/indexes/vla_tasks.jsonl").read_text().splitlines()[0])
    anchor = task["observations"][1]["anchor_frame_index"]
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("goal_value_mismatch:")
               and task["task_id"] in error and str(anchor) in error and field in error
               for error in result["errors"]), result["errors"]


def test_verifier_checks_goal_rows_and_task_goal_views(tmp_path):
    _, _, root = export_ready(tmp_path)
    task = json.loads(
        (root / "dataset/indexes/vla_tasks.jsonl").read_text().splitlines()[0])
    assert len(task["observations"]) >= 2
    second_row = task["observations"][1]["goal_labels"]["row_indices"][0]

    def case(name):
        target = tmp_path / name
        shutil.copytree(root, target)
        return target

    target = case("duplicate_goal_rows")
    mutate_index(target, "dataset/indexes/vla_tasks.jsonl",
                 lambda rows: rows[0]["observations"][1]["goal_labels"].update(
                     row_indices=rows[0]["observations"][1]["goal_labels"]["row_indices"] * 2))
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("goal_rows_duplicate:") and task["task_id"] in error
               for error in result["errors"]), result["errors"]

    target = case("invalid_goal_row")
    def invalidate_row(arrays):
        arrays["valid"][second_row] = False

    mutate_npz(target, "dataset/labels/navigation_goals.npz", invalidate_row)
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("goal_rows_identity_mismatch:") and task["task_id"] in error
               for error in result["errors"]), result["errors"]

    target = case("task_goals_only")
    mutate_index(target, "dataset/indexes/vla_tasks.jsonl",
                 lambda rows: rows[0]["goals"][1].update(units="m"))
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("task_goals_mismatch:") and task["task_id"] in error
               for error in result["errors"]), result["errors"]


def test_verifier_preserves_native_null_and_compares_metric_vectors(tmp_path):
    _, _, root = export_ready(tmp_path)
    native = verify_candidate_bundle(root)
    assert native["passed"] is True, native["errors"]
    task = json.loads(
        (root / "dataset/indexes/vla_tasks.jsonl").read_text().splitlines()[0])
    primary = task["observations"][0]
    assert primary["goal"]["goal_meters"] is None
    assert primary["goal"]["goal_body"] is None
    row = primary["goal_labels"]["row_indices"][0]
    with np.load(root / "dataset/labels/navigation_goals.npz", allow_pickle=False) as data:
        assert np.isnan(data["goal_meters"][row]).all()
        assert np.isnan(data["goal_body"][row]).all()

    bundle, sample_id = make_bundle(tmp_path / "metric_input")
    base = build(bundle, tmp_path / "metric_base", derivation_config())
    geometry = read_json(Path(base["derived_dir"]) / "geometry_checks.json")["samples"]
    scale_domain = next(iter(geometry.values()))["domains"][0]["scale_domain_id"]
    config = derivation_config()
    config["policy"]["scale"] = {"verified": True, "factor": 2.0, "unit": "m",
                                 "scale_domain_id": scale_domain, "source": "test"}
    config["policy"]["body_extrinsics"] = {"T_body_camera": np.eye(4).tolist(),
                                            "units": "m", "verified": True}
    built = build(bundle, tmp_path / "metric_derived", config)
    exported = export_candidate_bundle(bundle, Path(built["derived_dir"]),
                                       tmp_path / "metric_candidates")
    metric_root = Path(exported["bundle_dir"])
    metric = verify_candidate_bundle(metric_root)
    assert metric["passed"] is True, metric["errors"]
    metric_task = json.loads(
        (metric_root / "dataset/indexes/vla_tasks.jsonl").read_text().splitlines()[0])
    goal = metric_task["observations"][0]["goal"]
    assert goal["metric_ready"] is True
    assert goal["goal_meters"] is not None
    assert goal["goal_body"] is not None

    for field in ("goal_meters", "goal_body"):
        target = tmp_path / ("metric_" + field)
        shutil.copytree(metric_root, target)

        def change(rows, field=field):
            task = rows[0]
            goal = task["observations"][0]["goal"]
            goal[field] = [goal[field][0] + 100.0, goal[field][1], goal[field][2]]
            task["goals"][0] = goal
            task["goal"] = goal

        mutate_index(target, "dataset/indexes/vla_tasks.jsonl", change)
        result = verify_candidate_bundle(target)
        assert result["passed"] is False
        assert any(error.startswith("goal_value_mismatch:") and field in error
                   for error in result["errors"]), result["errors"]


def test_verifier_reports_malformed_goal_arrays(tmp_path):
    _, _, root = export_ready(tmp_path)

    def case(name, mutator):
        target = tmp_path / name
        shutil.copytree(root, target)
        mutate_npz(target, "dataset/labels/navigation_goals.npz", mutator)
        return verify_candidate_bundle(target)

    def drop_units(arrays):
        arrays.pop("units")

    def shorten_scale_status(arrays):
        arrays["scale_status"] = arrays["scale_status"][:-1]

    def short_camera(arrays):
        arrays["goal_camera"] = arrays["goal_camera"][:, :2]

    def partial_nan_meters(arrays):
        arrays["goal_meters"][0, 0] = 0.0

    def infinite_camera(arrays):
        arrays["goal_camera"][0, 0] = np.inf

    def slightly_shift_camera(arrays):
        arrays["goal_camera"][0, 0] *= 1 + 1e-10

    def shift_camera_beyond_tolerance(arrays):
        arrays["goal_camera"][0, 0] += 100.0

    result = case("missing_goal_field", drop_units)
    assert result["passed"] is False
    assert any(error.startswith("goal_labels_field_missing: units")
               for error in result["errors"]), result["errors"]

    result = case("goal_length_mismatch", shorten_scale_status)
    assert result["passed"] is False
    assert any(error.startswith("goal_labels_length_mismatch")
               for error in result["errors"]), result["errors"]

    result = case("goal_vector_shape_invalid", short_camera)
    assert result["passed"] is False
    assert any(error.startswith("goal_labels_shape_invalid: goal_camera")
               for error in result["errors"]), result["errors"]

    result = case("goal_partial_nan", partial_nan_meters)
    assert result["passed"] is False
    assert any(error.startswith("goal_value_mismatch:") and "goal_meters" in error
               for error in result["errors"]), result["errors"]

    result = case("goal_infinite_vector", infinite_camera)
    assert result["passed"] is False
    assert any(error.startswith("goal_value_mismatch:") and "goal_camera" in error
               for error in result["errors"]), result["errors"]

    result = case("goal_within_tolerance", slightly_shift_camera)
    assert result["passed"] is True, result["errors"]

    result = case("goal_beyond_tolerance", shift_camera_beyond_tolerance)
    assert result["passed"] is False
    assert any(error.startswith("goal_value_mismatch:") and "goal_camera" in error
               for error in result["errors"]), result["errors"]


def test_verifier_reports_invalid_scalar_label_arrays(tmp_path):
    _, _, root = export_ready(tmp_path)
    window = json.loads(
        (root / "dataset/indexes/wam_windows.jsonl").read_text().splitlines()[0])

    def case(name, relative, mutator):
        target = tmp_path / name
        shutil.copytree(root, target)
        mutate_npz(target, relative, mutator)
        return target

    def string_motion_anchor(arrays):
        arrays["anchor_frame_index"] = np.asarray(
            ["frame_" + str(value) for value in arrays["anchor_frame_index"]])

    target = case("motion_string_anchor", "dataset/labels/camera_motion.npz",
                  string_motion_anchor)
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("motion_labels_field_invalid: anchor_frame_index")
               for error in result["errors"]), result["errors"]
    with pytest.raises(ValueError, match="candidate_bundle_verification_failed"):
        load_candidate_window(target, window["window_id"])

    def nan_motion_future(arrays):
        arrays["future_frame_index"] = arrays["future_frame_index"].astype(float)
        arrays["future_frame_index"][0] = np.nan

    target = case("motion_nan_future", "dataset/labels/camera_motion.npz",
                  nan_motion_future)
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("motion_labels_field_invalid: future_frame_index")
               for error in result["errors"]), result["errors"]

    def scalar_window_id(arrays):
        arrays["window_id"] = np.asarray("wam_scalar")

    target = case("motion_scalar_window", "dataset/labels/camera_motion.npz",
                  scalar_window_id)
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("motion_labels_field_invalid: window_id")
               for error in result["errors"]), result["errors"]

    def string_goal_anchor(arrays):
        arrays["anchor_frame_index"] = np.asarray(
            ["frame_" + str(value) for value in arrays["anchor_frame_index"]])

    target = case("goal_string_anchor", "dataset/labels/navigation_goals.npz",
                  string_goal_anchor)
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("goal_labels_field_invalid: anchor_frame_index")
               for error in result["errors"]), result["errors"]

    def nan_goal_frame(arrays):
        arrays["goal_frame_index"] = arrays["goal_frame_index"].astype(float)
        arrays["goal_frame_index"][0] = np.nan

    target = case("goal_nan_frame", "dataset/labels/navigation_goals.npz",
                  nan_goal_frame)
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any(error.startswith("goal_labels_field_invalid: goal_frame_index")
               for error in result["errors"]), result["errors"]


def test_candidate_readers_reject_semantically_invalid_bundle(tmp_path, monkeypatch):
    from video2data.tasks.conversion.dataset_export import candidate_reader

    def forbidden(*args, **kwargs):
        raise AssertionError("decode must not run for an invalid bundle")

    monkeypatch.setattr(candidate_reader, "decode_rows", forbidden)
    _, _, root = export_ready(tmp_path)
    windows = [json.loads(line) for line in
               (root / "dataset/indexes/wam_windows.jsonl").read_text().splitlines()]
    window_id = windows[0]["window_id"]

    target = tmp_path / "reader_incomplete_labels"
    shutil.copytree(root, target)
    mutate_index(target, "dataset/indexes/wam_windows.jsonl",
                 lambda rows: rows[0]["labels"].update(
                     row_indices=rows[0]["labels"]["row_indices"][:1]))
    with pytest.raises(ValueError, match="candidate_bundle_verification_failed"):
        load_candidate_window(target, window_id)

    tasks = [json.loads(line) for line in
             (root / "dataset/indexes/vla_tasks.jsonl").read_text().splitlines()]
    task_id = tasks[0]["task_id"]

    target = tmp_path / "reader_goal_mismatch"
    shutil.copytree(root, target)

    def change(rows):
        task = rows[0]
        goal = task["observations"][1]["goal"]
        goal["goal_camera"] = [goal["goal_camera"][0] + 100.0,
                               goal["goal_camera"][1], goal["goal_camera"][2]]
        task["goals"][1] = goal

    mutate_index(target, "dataset/indexes/vla_tasks.jsonl", change)
    with pytest.raises(ValueError, match="candidate_bundle_verification_failed"):
        load_candidate_task(target, task_id)


def test_old_training_loader_does_not_admit_candidate_bundle(tmp_path):
    bundle, sample_id, root = export_ready(tmp_path)
    with pytest.raises(ValueError, match="release_manifest_missing"):
        load_wam_window(root, "wam_missing")
    with pytest.raises(ValueError, match="release_manifest_missing"):
        load_navigation_sample(root, sample_id)


def test_shared_coordinate_domain_across_windows_verifies_and_reads(tmp_path):
    bundle, sample_id = make_bundle(tmp_path, frames=40)
    samples = sample_rows(bundle)
    sample = samples[0]
    pts = sample["quality"]["pts"]
    sample["analysis"]["windows"] = [
        {"window_id": "window_1", "start_frame": 0, "end_frame_exclusive": 20,
         "start_pts": pts[0], "end_pts": pts[19]},
        {"window_id": "window_2", "start_frame": 20, "end_frame_exclusive": 40,
         "start_pts": pts[20], "end_pts": pts[39]},
    ]
    split_two_shot_segments(bundle, sample, 40)
    rewrite_bundle(bundle, samples)
    built = build(bundle, tmp_path / "derived_root", derivation_config())
    exported = export_candidate_bundle(bundle, Path(built["derived_dir"]),
                                       tmp_path / "candidates")
    root = Path(exported["bundle_dir"])
    verification = verify_candidate_bundle(root)
    assert verification["passed"] is True, verification["errors"]
    windows = [json.loads(line) for line in
               (root / "dataset/indexes/wam_windows.jsonl").read_text().splitlines()]
    assert len(windows) == 18
    loaded = load_candidate_window(root, windows[0]["window_id"])
    assert loaded["history_frames"] and loaded["future_frames"]


def test_verifier_rejects_forged_manifest_identity(tmp_path):
    bundle, sample_id, root = export_ready(
        tmp_path, instruction="沿街道向前飞行。", caption="街道与路口。")

    target = tmp_path / "forged_identity"
    shutil.copytree(root, target)
    manifest = read_json(target / "dataset/manifest.json")
    manifest["parent"]["manifest_sha256"] = "0" * 64
    (target / "dataset/manifest.json").write_bytes(canonical(manifest) + b"\n")
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any("parent_manifest_sha256_mismatch" in error
               or "bundle_id_mismatch" in error for error in result["errors"])

    target = tmp_path / "forged_counts"
    shutil.copytree(root, target)
    manifest = read_json(target / "dataset/manifest.json")
    manifest["counts"]["wam_windows"] = 999
    (target / "dataset/manifest.json").write_bytes(canonical(manifest) + b"\n")
    result = verify_candidate_bundle(target)
    assert result["passed"] is False
    assert any("count_mismatch" in error for error in result["errors"])

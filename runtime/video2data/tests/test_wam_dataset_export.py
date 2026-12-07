"""WAM 派生候选、标注回执、严格导出与独立加载。"""
import json
import shutil
from pathlib import Path

import pytest

from video2data.common.storage.local import read_json, sha256
from video2data.tasks.annotation.task_annotate import navigation_goal
from video2data.tasks.conversion.dataset_export.wam_dataset import (
    build_wam_dataset,
    load_navigation_sample,
    load_wam_window,
)
from video2data.tests.wam_fixtures import (
    add_unposed_sample,
    build,
    derivation_config,
    eligibility_for,
    make_bundle,
    make_two_shot_bundle,
    reviews_for,
    set_segments_execution,
)


def test_build_is_deterministic_and_leaves_parent_unchanged(tmp_path):
    bundle, sample_id = make_bundle(tmp_path, instruction="沿街道向前飞行。")
    before = {path.relative_to(bundle).as_posix(): sha256(path)
              for path in bundle.rglob("*") if path.is_file()}
    config = derivation_config(instruction_verified=True)
    first = build(bundle, tmp_path / "output", config)
    second = build(bundle, tmp_path / "output", config)
    assert first["derivation_id"] == second["derivation_id"]
    assert Path(first["derived_dir"]) == Path(second["derived_dir"])
    assert first["training_release_created"] is False
    after = {path.relative_to(bundle).as_posix(): sha256(path)
             for path in bundle.rglob("*") if path.is_file()}
    assert after == before
    derived = Path(first["derived_dir"])
    for name in ("identity.json", "config.json", "geometry_checks.json", "motion_labels.npz",
                 "goal_labels.npz", "tasks.jsonl", "windows.jsonl", "eligibility.json",
                 "report.json", "manifest.json"):
        assert (derived / name).is_file(), name

    changed = build(bundle, tmp_path / "output",
                    derivation_config(instruction_verified=True,
                                      policy={**config["policy"],
                                              "wam": {"history_frames": 3, "future_frames": 8}}))
    assert changed["derivation_id"] != first["derivation_id"]
    assert changed["report"]["hdf5_contract_comparison"]["missing"]


def test_candidate_export_creates_no_training_release(tmp_path):
    bundle, _ = make_bundle(tmp_path)
    config = derivation_config()
    built = build(bundle, tmp_path / "output", config)
    exported = build_wam_dataset(bundle, dict(config, action="export",
                                              derivation_id=built["derivation_id"]),
                                 tmp_path / "output", require_eligible=False)
    assert exported["training_release_created"] is False
    assert not (tmp_path / "output" / "training_releases").exists()
    assert exported["candidate_report"]["profiles"]


def test_strict_export_requires_bound_reviews_and_creates_loadable_release(tmp_path):
    bundle, sample_id = make_bundle(tmp_path, source_start=10,
                                    instruction="沿街道向前飞行，最后停在路口上方。")
    config = derivation_config(instruction_verified=True)
    built, eligibility, derived = eligibility_for(bundle, tmp_path / "output", config)
    strict = dict(config, action="export", derivation_id=built["derivation_id"])
    failed = build_wam_dataset(bundle, strict, tmp_path / "output", require_eligible=True)
    assert failed["training_release_created"] is False
    assert failed["failed_profiles"]

    reviews = reviews_for(eligibility, sample_id,
                          ["wam_camera_motion_native_v1", "vla_goal3d_native_v1"])
    exported = build_wam_dataset(bundle, dict(strict, reviews=reviews), tmp_path / "output",
                                 require_eligible=True)
    assert exported["training_release_created"] is True
    assert exported["ok"] is True
    release = Path(exported["release_dir"])
    for name in ("videos", "windows.jsonl", "motion_labels.npz", "goal_labels.npz",
                 "tasks.jsonl", "metadata.json", "manifest.json"):
        assert (release / name).exists(), name

    moved = tmp_path / "moved_release"
    shutil.move(str(release), moved)
    shutil.move(str(tmp_path / "output"), str(tmp_path / "hidden_output"))
    windows = [json.loads(line) for line in (moved / "windows.jsonl").read_text().splitlines()]
    window = next(item for item in windows if item["profile"] == "wam_camera_motion_native_v1")
    loaded = load_wam_window(moved, window["window_id"])
    assert loaded["history_frames"] and loaded["future_frames"]
    assert loaded["labels"]
    assert loaded["window_id"] == window["window_id"]
    first = window["history"][0]
    assert first["source_frame_index"] == 10 and first["local_frame_index"] == 0

    navigation = load_navigation_sample(moved, sample_id)
    assert navigation["tasks"]
    task = navigation["tasks"][0]
    assert task["instruction"].startswith("沿街道向前飞行")
    assert task["history_frames"] and task["goals"]


def test_strict_export_reports_partial_profile_failure_without_empty_release(tmp_path):
    bundle, _ = make_bundle(tmp_path, instruction="沿街道向前飞行。")
    config = derivation_config(instruction_verified=True,
                               profiles=["wam_camera_motion_native_v1", "vla_goal3d_metric_v1"])
    built, eligibility, _ = eligibility_for(bundle, tmp_path / "output", config)
    reviews = reviews_for(eligibility, "sample_1", ["wam_camera_motion_native_v1"])
    exported = build_wam_dataset(bundle, dict(config, action="export",
                                              derivation_id=built["derivation_id"], reviews=reviews),
                                 tmp_path / "output", require_eligible=True)
    assert exported["training_release_created"] is True
    assert exported["ok"] is False
    assert "vla_goal3d_metric_v1" in exported["failed_profiles"]


def test_annotate_creates_new_version_and_reuses_receipts(tmp_path, monkeypatch):
    bundle, sample_id = make_bundle(tmp_path)
    config = derivation_config(
        annotation={"model": {"mode": "shared", "endpoint": "http://127.0.0.1:9/v1/chat/completions",
                              "model": "fake-vlm", "revision": "r1",
                              "sample_fps": 8, "max_frames": 24}})
    base = build(bundle, tmp_path / "output", config)
    base_manifest = sha256(Path(base["derived_dir"]) / "manifest.json")

    class FakeModel:
        calls = []
        content = json.dumps({"instruction": "沿街道向前飞行，最后停在路口上方。",
                              "evidence_frames": [0, 10, 12]})
        fail = False

        def __init__(self, model):
            self.model = model
            self.receipts = [{"client_request_id": "fake"}]
            FakeModel.calls.append(model)

        def post(self, payload, context=None):
            if FakeModel.fail:
                raise RuntimeError("shared_http_500")
            return {"model": self.model["model"],
                    "choices": [{"message": {"content": FakeModel.content}}]}

    monkeypatch.setattr(navigation_goal, "SharedModelClient", FakeModel)
    annotated = build_wam_dataset(bundle, dict(config, action="annotate",
                                               derivation_id=base["derivation_id"]),
                                  tmp_path / "output", require_eligible=False)
    assert annotated["derivation_id"] != base["derivation_id"]
    assert sha256(Path(base["derived_dir"]) / "manifest.json") == base_manifest
    calls = len(FakeModel.calls)
    again = build_wam_dataset(bundle, dict(config, action="annotate",
                                           derivation_id=base["derivation_id"]),
                              tmp_path / "output", require_eligible=False)
    assert again["derivation_id"] == annotated["derivation_id"]
    assert len(FakeModel.calls) == calls
    tasks = [json.loads(line) for line in
             (Path(annotated["derived_dir"]) / "tasks.jsonl").read_text().splitlines()]
    assert tasks[0]["instruction"]["instruction_origin"] == "hindsight_generated"


def test_tampered_or_manifestless_release_is_rejected(tmp_path):
    bundle, _ = make_bundle(tmp_path, instruction="沿街道向前飞行。")
    config = derivation_config(instruction_verified=True)
    built, eligibility, _ = eligibility_for(bundle, tmp_path / "output", config)
    reviews = reviews_for(eligibility, "sample_1",
                          ["wam_camera_motion_native_v1", "vla_goal3d_native_v1"])
    exported = build_wam_dataset(bundle, dict(config, action="export",
                                              derivation_id=built["derivation_id"], reviews=reviews),
                                 tmp_path / "output", require_eligible=True)
    release = Path(exported["release_dir"])
    npz = release / "motion_labels.npz"
    npz.write_bytes(npz.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="file_integrity_failed"):
        load_wam_window(release, "wam_missing")
    npz.write_bytes(npz.read_bytes()[:-6])
    (release / "manifest.json").unlink()
    with pytest.raises(ValueError, match="release_manifest_missing"):
        load_wam_window(release, "wam_missing")


def test_video_tamper_and_interrupted_release_are_rejected(tmp_path):
    bundle, _ = make_bundle(tmp_path, instruction="沿街道向前飞行。")
    config = derivation_config(instruction_verified=True)
    built, eligibility, _ = eligibility_for(bundle, tmp_path / "output", config)
    reviews = reviews_for(eligibility, "sample_1",
                          ["wam_camera_motion_native_v1", "vla_goal3d_native_v1"])
    exported = build_wam_dataset(bundle, dict(config, action="export",
                                              derivation_id=built["derivation_id"], reviews=reviews),
                                 tmp_path / "output", require_eligible=True)
    release = Path(exported["release_dir"])
    video = next((release / "videos").glob("*.mp4"))
    video.write_bytes(video.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="file_integrity_failed"):
        load_wam_window(release, "wam_missing")
    (release / "manifest.json").unlink()
    with pytest.raises(ValueError, match="release_manifest_missing"):
        build_wam_dataset(bundle, dict(config, action="export",
                                       derivation_id=built["derivation_id"], reviews=reviews),
                          tmp_path / "output", require_eligible=True)


def test_corrupt_derived_version_is_not_overwritten(tmp_path):
    bundle, _ = make_bundle(tmp_path)
    config = derivation_config()
    built = build(bundle, tmp_path / "output", config)
    (Path(built["derived_dir"]) / "motion_labels.npz").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="file_integrity_failed"):
        build(bundle, tmp_path / "output", config)


def test_new_review_snapshot_changes_release_identity(tmp_path):
    bundle, _ = make_bundle(tmp_path, instruction="沿街道向前飞行。")
    config = derivation_config(instruction_verified=True)
    built, eligibility, _ = eligibility_for(bundle, tmp_path / "output", config)
    reviews = reviews_for(eligibility, "sample_1",
                          ["wam_camera_motion_native_v1", "vla_goal3d_native_v1"])
    first = build_wam_dataset(bundle, dict(config, action="export",
                                           derivation_id=built["derivation_id"], reviews=reviews),
                              tmp_path / "output", require_eligible=True)
    extended = reviews + [dict(reviews[0], review_id="r3", reviewer="second")]
    second = build_wam_dataset(bundle, dict(config, action="export",
                                            derivation_id=built["derivation_id"], reviews=extended),
                               tmp_path / "output", require_eligible=True)
    assert first["release_id"] != second["release_id"]
    assert Path(first["release_dir"]).is_dir() and Path(second["release_dir"]).is_dir()


def test_cli_actions_and_strict_failure_exit_code(tmp_path, capsys):
    from scripts.video2data.pipeline.build_wam_dataset import main
    bundle, _ = make_bundle(tmp_path, instruction="沿街道向前飞行。")
    config = derivation_config(instruction_verified=True)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    arguments = ["--review-dir", str(bundle), "--config", str(config_path),
                 "--output-root", str(tmp_path / "output")]
    assert main(arguments + ["--action", "build"]) == 0
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert main(arguments + ["--action", "export", "--derivation-id",
                             result["derivation_id"]]) == 0
    capsys.readouterr()
    assert main(arguments + ["--action", "export", "--derivation-id",
                             result["derivation_id"], "--require-eligible"]) == 1


def test_export_rejects_changed_frozen_config(tmp_path):
    bundle, _ = make_bundle(tmp_path, instruction="沿街道向前飞行。")
    config = derivation_config(instruction_verified=True)
    built = build(bundle, tmp_path / "output", config)
    changed = derivation_config(instruction_verified=True)
    changed["policy"]["eligibility"]["training_eligibility"] = {"verified": False}
    with pytest.raises(ValueError, match="derivation_config_changed"):
        build_wam_dataset(bundle, dict(changed, action="export",
                                       derivation_id=built["derivation_id"]),
                          tmp_path / "output", require_eligible=True)


def test_strict_export_does_not_publish_without_segments(tmp_path):
    bundle, _ = make_bundle(tmp_path)
    set_segments_execution(bundle, "failed")
    config = derivation_config(profiles=["video_pretrain"])
    built = build(bundle, tmp_path / "output", config)
    exported = build_wam_dataset(bundle, dict(config, action="export",
                                              derivation_id=built["derivation_id"]),
                                 tmp_path / "output", require_eligible=True)
    assert exported["training_release_created"] is False
    assert exported["ok"] is False
    assert "video_pretrain" in exported["failed_profiles"]


def test_strict_vla_exports_only_admitted_reviewed_tasks(tmp_path):
    bundle, _ = make_two_shot_bundle(tmp_path, instruction="沿街道向前飞行。")
    config = derivation_config(profiles=["vla_goal3d_native_v1"])
    built, eligibility, _ = eligibility_for(bundle, tmp_path / "output", config)
    tasks = eligibility["samples"][0]["tasks"]
    assert len(tasks) == 2
    digest = eligibility["samples"][0]["candidate_digest"]
    review = {"review_id": "r1", "profile": "vla_goal3d_native_v1", "decision": "keep",
              "reviewer": "tester", "candidate_digest": digest, "task_id": tasks[0]}
    exported = build_wam_dataset(bundle, dict(config, action="export",
                                              derivation_id=built["derivation_id"], reviews=[review]),
                                 tmp_path / "output", require_eligible=True)
    assert exported["training_release_created"] is True
    released = [json.loads(line) for line in
                (Path(exported["release_dir"]) / "tasks.jsonl").read_text().splitlines()]
    assert [task["task_id"] for task in released] == [tasks[0]]
    assert released[0]["instruction"]["admitted"] is True
    navigation = load_navigation_sample(Path(exported["release_dir"]), "sample_1")
    assert [task["task_id"] for task in navigation["tasks"]] == [tasks[0]]


def test_metric_release_success_path_uses_unified_scale_evidence(tmp_path):
    bundle, sample_id = make_bundle(tmp_path, instruction="沿街道向前飞行。")
    base = derivation_config(instruction_verified=True)
    first = build(bundle, tmp_path / "output", base)
    geometry = read_json(Path(first["derived_dir"]) / "geometry_checks.json")["samples"]
    sample_id = next(iter(geometry))
    scale_domain = geometry[sample_id]["domains"][0]["scale_domain_id"]
    config = derivation_config(
        sample_id, instruction_verified=True, profiles=["vla_goal3d_metric_v1"],
        policy={"geometry": {}, "wam": {"history_frames": 4, "future_frames": 8}, "goal": {},
                "scale": {"verified": True, "factor": 1.0, "unit": "m",
                          "scale_domain_id": scale_domain, "source": "test"},
                "eligibility": {"accept_native_scale_proxy": True,
                                "accepted_scale_domains": ["all"],
                                "training_eligibility": {"verified": True, "source": "test"},
                                "require_review": True,
                                "target_coordinate_frame": "camera"}})
    built, eligibility, _ = eligibility_for(bundle, tmp_path / "output", config)
    task_id = eligibility["samples"][0]["tasks"][0]
    digest = eligibility["samples"][0]["candidate_digest"]
    review = {"review_id": "r1", "profile": "vla_goal3d_metric_v1", "decision": "keep",
              "reviewer": "tester", "candidate_digest": digest, "task_id": task_id}
    exported = build_wam_dataset(bundle, dict(config, action="export",
                                              derivation_id=built["derivation_id"], reviews=[review]),
                                 tmp_path / "output", require_eligible=True)
    assert exported["training_release_created"] is True
    released = load_navigation_sample(Path(exported["release_dir"]), sample_id)
    goal = released["tasks"][0]["goals"][0]
    assert goal["metric_ready"] is True
    assert goal["goal_meters"] is not None


def test_conflicting_scale_evidence_is_rejected(tmp_path):
    bundle, _ = make_bundle(tmp_path)
    config = derivation_config(instruction_verified=True)
    config["policy"]["scale"] = {"verified": True, "factor": 2.0, "unit": "m",
                                 "scale_domain_id": "scale_x", "source": "a"}
    config["policy"]["eligibility"]["metric_scale"] = {
        "verified": True, "factor": 999.0, "unit": "m",
        "scale_domain_id": "scale_x", "source": "b"}
    with pytest.raises(ValueError, match="scale_evidence_conflict"):
        build(bundle, tmp_path / "output", config)


def test_default_splits_group_identical_sources(tmp_path):
    bundle, _ = make_bundle(tmp_path)
    add_unposed_sample(bundle)
    config = derivation_config(profiles=["video_pretrain"])
    config.pop("sample_groups", None)
    built = build(bundle, tmp_path / "output", config)
    exported = build_wam_dataset(bundle, dict(config, action="export",
                                              derivation_id=built["derivation_id"]),
                                 tmp_path / "output", require_eligible=True)
    assert exported["training_release_created"] is True
    metadata = read_json(Path(exported["release_dir"]) / "metadata.json")
    groups = metadata["group_splits"]
    assert len(groups) == 1
    splits = {sample: info["split"] for info in groups.values() for sample in info["sample_ids"]}
    assert splits["sample_1"] == splits["sample_2"]


def test_explicit_groups_must_cover_selected_samples(tmp_path):
    bundle, _ = make_bundle(tmp_path)
    add_unposed_sample(bundle)
    config = derivation_config(profiles=["video_pretrain"])
    config["sample_groups"] = [{"group_id": "only", "sample_ids": ["sample_1"]}]
    built = build(bundle, tmp_path / "output", config)
    with pytest.raises(ValueError, match="split_group_missing"):
        build_wam_dataset(bundle, dict(config, action="export",
                                       derivation_id=built["derivation_id"]),
                          tmp_path / "output", require_eligible=True)


def test_output_root_cannot_overlap_the_parent_bundle(tmp_path):
    bundle, _ = make_bundle(tmp_path)
    with pytest.raises(ValueError, match="output_overlaps_parent_bundle"):
        build(bundle, bundle, derivation_config())
    with pytest.raises(ValueError, match="output_overlaps_parent_bundle"):
        build(bundle, bundle / "inside", derivation_config())


def test_navigation_goals_use_their_own_anchor_history(tmp_path):
    bundle, _ = make_bundle(tmp_path, instruction="沿街道向前走。")
    result = build(bundle, tmp_path / "output", derivation_config(instruction_verified=True))
    tasks = [json.loads(line) for line in
             (Path(result["derived_dir"]) / "tasks.jsonl").read_text().splitlines()]
    goals = tasks[0]["goals"]
    assert len(goals) > 1
    assert goals[0]["training_input_frame_indices"] == [0, 1, 2, 3]
    assert goals[1]["anchor_frame_index"] == 4
    assert goals[1]["training_input_frame_indices"] == [1, 2, 3, 4]
    assert all(goal["training_input_frame_indices"][-1] == goal["anchor_frame_index"]
               for goal in goals)


def test_navigation_loader_pairs_each_goal_with_its_observation(tmp_path):
    bundle, sample_id = make_bundle(tmp_path, instruction="沿街道向前走。")
    config = derivation_config(instruction_verified=True, profiles=["vla_goal3d_native_v1"])
    built, eligibility, _ = eligibility_for(bundle, tmp_path / "output", config)
    reviews = reviews_for(eligibility, sample_id, ["vla_goal3d_native_v1"])
    result = build_wam_dataset(bundle, dict(config, action="export",
                                           derivation_id=built["derivation_id"], reviews=reviews),
                               tmp_path / "output", require_eligible=True)
    loaded = load_navigation_sample(Path(result["release_dir"]), sample_id)
    observations = loaded["tasks"][0].get("observations", [])
    assert len(observations) == 9
    assert observations[1]["goal"]["anchor_frame_index"] == 4
    assert observations[1]["history_frame_indices"] == [1, 2, 3, 4]
    assert len(observations[1]["history_frames"]) == 4


def test_annotation_cli_returns_failure_when_model_task_fails(tmp_path, monkeypatch, capsys):
    from scripts.video2data.pipeline.build_wam_dataset import main

    class FailingModel:
        def __init__(self, config):
            pass

        def post(self, payload, context=None):
            raise RuntimeError("shared_response_content_empty")

    monkeypatch.setattr(navigation_goal, "SharedModelClient", FailingModel)
    bundle, _ = make_bundle(tmp_path)
    config = derivation_config()
    config["annotation"] = {"model": {"model": "fake", "revision": "r1"}}
    built = build(bundle, tmp_path / "output", config)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    code = main(["--review-dir", str(bundle), "--config", str(config_path),
                 "--output-root", str(tmp_path / "output"), "--action", "annotate",
                 "--derivation-id", built["derivation_id"]])
    response = json.loads(capsys.readouterr().out)
    assert code == 1
    assert response["ok"] is False
    assert response["failed_tasks"]


def test_navigation_release_excludes_goals_outside_the_task(tmp_path):
    import numpy as np

    bundle, sample_id = make_bundle(tmp_path, instruction="沿街道向前走。")
    config = derivation_config(instruction_verified=True, profiles=["vla_goal3d_native_v1"])
    first = build(bundle, tmp_path / "output", config)
    geometry = read_json(Path(first["derived_dir"]) / "geometry_checks.json")["samples"][sample_id]
    domain_id = geometry["domains"][0]["coordinate_frame_id"]
    config["tasks"] = [{"sample_id": sample_id, "coordinate_frame_id": domain_id,
                        "task_end_frame": 6}]
    built, eligibility, _ = eligibility_for(bundle, tmp_path / "output", config)
    reviews = reviews_for(eligibility, sample_id, ["vla_goal3d_native_v1"])
    exported = build_wam_dataset(bundle, dict(config, action="export",
                                              derivation_id=built["derivation_id"], reviews=reviews),
                                  tmp_path / "output", require_eligible=True)
    release = Path(exported["release_dir"])
    loaded = load_navigation_sample(release, sample_id)
    assert [o["goal"]["anchor_frame_index"] for o in loaded["tasks"][0]["observations"]] == [3, 4, 5]
    with np.load(release / "goal_labels.npz", allow_pickle=False) as labels:
        assert labels["valid"].all()
        assert labels["anchor_frame_index"].tolist() == [3, 4, 5]


def test_navigation_release_goal_tracks_first_mappable_observation(tmp_path):
    from video2data.tests.wam_fixtures import sample_rows, rewrite_bundle

    bundle, sample_id = make_bundle(tmp_path, instruction="沿街道向前走。")
    samples = sample_rows(bundle)
    sample = samples[0]
    sample["segments"]["segments"][0]["start_frame"] = 1
    mapping_path = bundle / sample["segments"]["artifact_dir"] / "segment_1.jsonl"
    mapping = mapping_path.read_text().splitlines()
    mapping_path.write_text("\n".join(mapping[1:]) + "\n")
    rewrite_bundle(bundle, samples)
    config = derivation_config(instruction_verified=True, profiles=["vla_goal3d_native_v1"])
    built, eligibility, _ = eligibility_for(bundle, tmp_path / "output", config)
    exported = build_wam_dataset(bundle, dict(config, action="export",
                                              derivation_id=built["derivation_id"],
                                              reviews=reviews_for(eligibility, sample_id,
                                                                  ["vla_goal3d_native_v1"])),
                                  tmp_path / "output", require_eligible=True)
    loaded = load_navigation_sample(Path(exported["release_dir"]), sample_id)["tasks"][0]
    assert loaded["goal"]["anchor_frame_index"] == 4
    assert loaded["observations"][0]["history_frame_indices"] == [1, 2, 3, 4]
    assert [goal["anchor_frame_index"] for goal in loaded["goals"]] == list(range(4, 12))

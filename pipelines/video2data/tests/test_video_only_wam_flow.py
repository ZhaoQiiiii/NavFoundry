"""仅视频输入 → 复核包 fixture → 派生 → 独立加载的合成闭环。"""
import json
from pathlib import Path

from video2data.common.storage.local import read_json
from video2data.configs.sections import load_video_template
from video2data.tasks.acquisition.web_video_ingest.video_input import prepare_video_input
from video2data.tasks.conversion.dataset_export.wam_dataset import build_wam_dataset
from video2data.tests.wam_fixtures import (
    add_unposed_sample,
    build,
    derivation_config,
    eligibility_for,
    make_bundle,
    reviews_for,
    rewrite_bundle,
    sample_rows,
)

TEMPLATE = Path(__file__).resolve().parents[3] / "pipelines/video2data/configs/base.yaml"


def test_video_only_config_feeds_a_derived_candidate(tmp_path):
    bundle, sample_id = make_bundle(tmp_path, instruction="沿街道向前飞行。")
    source = tmp_path / "source.mp4"
    template = load_video_template(TEMPLATE)
    config = prepare_video_input(source, template, tmp_path / "work", source_kind="real",
                                 reference="沿街道向前飞行。")
    assert config["inputs"][0]["kind"] == "video"
    assert config["inputs"][0]["path"] == str(source.resolve())
    assert config["inputs"][0]["source_kind"] == "real"

    built, eligibility, derived = eligibility_for(
        bundle, tmp_path / "output", derivation_config(instruction_verified=True))
    sample = eligibility["samples"][0]
    assert sample["sample_id"] == sample_id
    assert sample["profiles"]["video_pretrain"]["eligible"] is True
    assert sample["profiles"]["wam_camera_motion_native_v1"]["candidate"] is True
    assert (derived / "motion_labels.npz").is_file()


def test_partial_sample_failure_keeps_the_good_candidate(tmp_path):
    bundle, good_id = make_bundle(tmp_path, instruction="沿街道向前飞行。")
    bad_id = add_unposed_sample(bundle)
    config = derivation_config(instruction_verified=True)
    built, eligibility, _ = eligibility_for(bundle, tmp_path / "output", config)
    by_id = {row["sample_id"]: row for row in eligibility["samples"]}
    assert by_id[good_id]["profiles"]["wam_camera_motion_native_v1"]["candidate"] is True
    assert by_id[bad_id]["profiles"]["wam_camera_motion_native_v1"]["candidate"] is False
    assert "geometry_not_accepted" in by_id[bad_id]["profiles"]["wam_camera_motion_native_v1"]["reasons"]

    reviews = reviews_for(eligibility, good_id,
                          ["wam_camera_motion_native_v1", "vla_goal3d_native_v1"])
    exported = build_wam_dataset(bundle, dict(config, action="export",
                                              derivation_id=built["derivation_id"], reviews=reviews),
                                 tmp_path / "output", require_eligible=True)
    assert exported["training_release_created"] is True
    assert exported["ok"] is True
    windows = [json.loads(line) for line in
               (Path(exported["release_dir"]) / "windows.jsonl").read_text().splitlines()]
    assert windows and all(window["sample_id"] == good_id for window in windows)


def test_zero_qualified_samples_do_not_create_a_release(tmp_path):
    bundle, _ = make_bundle(tmp_path)
    add_unposed_sample(bundle)
    bad_only = [row for row in sample_rows(bundle) if row["sample_id"] == "sample_2"]
    rewrite_bundle(bundle, bad_only)
    config = derivation_config(instruction_verified=True,
                               profiles=["wam_camera_motion_native_v1"])
    built, eligibility, _ = eligibility_for(bundle, tmp_path / "output", config)
    assert eligibility["samples"][0]["profiles"]["wam_camera_motion_native_v1"]["candidate"] is False
    exported = build_wam_dataset(bundle, dict(config, action="export",
                                              derivation_id=built["derivation_id"], reviews=[]),
                                 tmp_path / "output", require_eligible=True)
    assert exported["training_release_created"] is False
    assert exported["ok"] is False
    assert not (tmp_path / "output" / "training_releases" / f"release_{exported.get('release_id', '')}").exists()


def test_old_bundle_with_vipe_shots_is_read(tmp_path):
    bundle, sample_id = make_bundle(tmp_path)
    rows = sample_rows(bundle)
    sample = rows[0]
    pose_rows = sample["source_pose"]["rows"]
    sample["source_pose"] = {"execution": "not_applicable", "rows": []}
    sample["vipe"] = {"execution": "succeeded", "backend": "vipe", "shots": [{
        "window_id": "window_1", "execution": "succeeded", "intrinsics_units": "pixels",
        "start_frame": 0, "end_frame_exclusive": len(sample["quality"]["pts"]),
        "rows": pose_rows}]}
    rewrite_bundle(bundle, [sample])

    built = build(bundle, tmp_path / "output", derivation_config(instruction_verified=True))
    eligibility = read_json(Path(built["derived_dir"]) / "eligibility.json")
    assert eligibility["samples"][0]["sample_id"] == sample_id
    assert eligibility["samples"][0]["windows"]
    assert built["report"]["counts"]["valid_windows"] > 0

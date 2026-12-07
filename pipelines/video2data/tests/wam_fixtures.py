"""Synthetic parent review bundles shared by the WAM derivation tests."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from video2data.common.io.video import extract_clip, probe
from video2data.common.storage.local import atomic_json, canonical, inventory, read_json, sha256
from video2data.tasks.conversion.dataset_export.wam_dataset import build_wam_dataset


def make_video(path, frames, rate=20):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc2=size=64x64:rate={rate}:duration={frames / rate}",
                    "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", str(path)],
                   check=True)
    _, pts = probe(path)
    return pts


def make_bundle(tmp_path, source_start=0, frames=20, instruction=None):
    bundle = tmp_path / "parent" / "published" / "review_test"
    bundle.mkdir(parents=True)
    sample_id = "sample_1"
    source = tmp_path / "source.mp4"
    source_pts = make_video(source, source_start + frames)
    artifacts = bundle / "artifacts" / sample_id
    register = artifacts / "register" / "run"
    register.mkdir(parents=True)
    shutil.copyfile(source, register / "video.mp4")
    segments = artifacts / "segments" / "run"
    segments.mkdir(parents=True)
    clip = segments / "segment_1.mp4"
    clip_pts = extract_clip(source, clip, source_start, source_start + frames)
    mapping = [{"segment_frame_index": index, "source_frame_index": source_start + index,
                "source_pts_seconds": source_pts[source_start + index],
                "clip_pts_seconds": clip_pts[index],
                "source_asset_id": "asset_" + sha256(source)}
               for index in range(frames)]
    (segments / "segment_1.jsonl").write_bytes(b"".join(canonical(row) + b"\n" for row in mapping))
    rows = []
    for index in range(source_start, source_start + frames):
        value = np.eye(4)
        value[0, 3] = (index - source_start) * 0.05
        rows.append({"source_frame_index": index, "source_pts_seconds": source_pts[index],
                     "c2w": value.tolist(), "position": value[:3, 3].tolist(),
                     "intrinsics": [50.0, 50.0, 32.0, 32.0]})
    window = {"window_id": "window_1", "start_frame": source_start,
              "end_frame_exclusive": source_start + frames, "start_pts": source_pts[source_start],
              "end_pts": source_pts[source_start + frames - 1]}
    sample = {
        "sample_id": sample_id,
        "source": {"kind": "video", "path": str(source), "sha256": sha256(source)},
        "register": {"execution": "succeeded", "artifact_dir": f"artifacts/{sample_id}/register/run",
                     "assets": [{"role": "video", "sha256": sha256(source),
                                 "source_uri": source.as_uri()}]},
        "quality": {"readable": True, "status": "passed",
                    "stream": {"width": 64, "height": 64}, "pts": source_pts},
        "analysis": {"execution": "succeeded", "windows": [window]},
        "source_pose": {"execution": "succeeded", "origin": "source_provided_camera_estimate",
                        "intrinsics_units": "pixels", "scale": "source_native_unvalidated",
                        "metric_ground_truth": False, "pose_format": "c2w_4x4",
                        "camera_axes": "OpenCV_right_down_forward", "rows": rows},
        "vipe": {"execution": "not_applicable", "shots": []},
        "qwen": {"execution": "succeeded", "results": []},
        "semantic_gate": {"execution": "succeeded", "rows": []},
        "segments": {"execution": "succeeded",
                     "artifact_dir": f"artifacts/{sample_id}/segments/run",
                     "segments": [{"segment_id": "segment_1", "start_frame": source_start,
                                   "end_frame_exclusive": source_start + frames,
                                   "media": "segment_1.mp4", "mapping": "segment_1.jsonl",
                                   "analysis_window_id": "window_1"}]},
        "human_review_status": "keep", "training_eligible": False,
    }
    if instruction is not None:
        sample["source"]["instruction"] = instruction
    (bundle / "samples.jsonl").write_bytes(canonical(sample) + b"\n")
    atomic_json(bundle / "parameters.json", {"namespace": "test"})
    files = inventory(bundle)
    atomic_json(bundle / "dataset_manifest.json",
                {"schema_version": "test", "dataset_version": "review_test",
                 "run_id": "run", "sample_ids": [sample_id], "files": files})
    return bundle, sample_id


def sample_rows(bundle):
    return [json.loads(line) for line in (bundle / "samples.jsonl").read_text().splitlines() if line.strip()]


def rewrite_bundle(bundle, samples):
    (bundle / "samples.jsonl").write_bytes(b"".join(canonical(row) + b"\n" for row in samples))
    manifest = read_json(bundle / "dataset_manifest.json")
    files = [row for row in inventory(bundle) if row["path"] != "dataset_manifest.json"]
    atomic_json(bundle / "dataset_manifest.json",
                dict(manifest, files=files, sample_ids=[row["sample_id"] for row in samples]))


def add_unposed_sample(bundle):
    samples = sample_rows(bundle)
    good = samples[0]
    bad = json.loads(json.dumps(good))
    bad["sample_id"] = "sample_2"
    bad["source_pose"] = {"execution": "not_applicable", "rows": []}
    bad["vipe"] = {"execution": "blocked", "reason": "gpu_deferred_by_user", "shots": []}
    bad.pop("segments", None)
    rewrite_bundle(bundle, [good, bad])
    return bad["sample_id"]


def make_two_shot_bundle(tmp_path, instruction=None):
    bundle, sample_id = make_bundle(tmp_path, frames=40, instruction=instruction)
    sample = sample_rows(bundle)[0]
    split_two_shot_segments(bundle, sample, 40)
    pose_rows = sample["source_pose"]["rows"]
    windows = [{"window_id": "window_1", "start_frame": 0, "end_frame_exclusive": 20,
                "start_pts": sample["quality"]["pts"][0], "end_pts": sample["quality"]["pts"][19]},
               {"window_id": "window_2", "start_frame": 20, "end_frame_exclusive": 40,
                "start_pts": sample["quality"]["pts"][20], "end_pts": sample["quality"]["pts"][39]}]
    sample["analysis"]["windows"] = windows
    sample["source_pose"] = {"execution": "not_applicable", "rows": []}
    sample["vipe"] = {"execution": "succeeded", "backend": "vipe", "shots": [
        {"window_id": "window_1", "execution": "succeeded", "intrinsics_units": "pixels",
         "start_frame": 0, "end_frame_exclusive": 20, "rows": pose_rows[:20]},
        {"window_id": "window_2", "execution": "succeeded", "intrinsics_units": "pixels",
         "start_frame": 20, "end_frame_exclusive": 40, "rows": pose_rows[20:]},
    ]}
    rewrite_bundle(bundle, [sample])
    return bundle, sample_id


def split_two_shot_segments(bundle, sample, frames):
    """把一个 40 帧片段拆成两个窗口各自的片段与映射。"""
    source = Path(sample["source"]["path"])
    segments_dir = bundle / sample["segments"]["artifact_dir"]
    old_mapping = [json.loads(line) for line in
                   (segments_dir / "segment_1.jsonl").read_text().splitlines() if line.strip()]
    (segments_dir / "segment_1.mp4").unlink()
    (segments_dir / "segment_1.jsonl").unlink()
    entries = []
    for count, (start, end) in enumerate(((0, frames // 2), (frames // 2, frames)), start=1):
        name = f"segment_{count}"
        clip = segments_dir / f"{name}.mp4"
        clip_pts = extract_clip(source, clip, start, end)
        rows = []
        for local, frame in enumerate(range(start, end)):
            previous = old_mapping[frame]
            rows.append({"segment_frame_index": local, "source_frame_index": frame,
                         "source_pts_seconds": previous["source_pts_seconds"],
                         "clip_pts_seconds": clip_pts[local],
                         "source_asset_id": previous["source_asset_id"]})
        (segments_dir / f"{name}.jsonl").write_bytes(
            b"".join(canonical(row) + b"\n" for row in rows))
        entries.append({"segment_id": name, "start_frame": start,
                        "end_frame_exclusive": end, "media": f"{name}.mp4",
                        "mapping": f"{name}.jsonl",
                        "analysis_window_id": f"window_{count}"})
    sample["segments"]["segments"] = entries


def set_segments_execution(bundle, execution):
    samples = sample_rows(bundle)
    samples[0]["segments"]["execution"] = execution
    rewrite_bundle(bundle, samples)


def add_outputs(bundle, caption=None):
    """生成 production 同款冻结 outputs 四件套，再重写父包清单。"""
    from video2data.tasks.conversion.dataset_export.media_bundle import export_bundles

    samples = sample_rows(bundle)
    for sample in samples:
        if caption is not None:
            sample["qwen"]["results"].append({
                "analysis_window_id": "window_1", "caption_version": "fixture-caption-v1",
                "observation": {"caption": caption},
                "evidence": [{"source_frame_index": 0}],
                "model": {"model": "fixture-vlm", "revision": "r1"}})
    export_bundles(bundle, samples, read_json(bundle / "dataset_manifest.json")["dataset_version"])
    rewrite_bundle(bundle, samples)
    return samples


def derivation_config(sample_id="sample_1", **overrides):
    payload = {
        "schema_version": "wam-derived-config-v1",
        "profiles": ["wam_camera_motion_native_v1", "vla_goal3d_native_v1"],
        "policy": {"geometry": {}, "wam": {"history_frames": 4, "future_frames": 8},
                   "goal": {},
                   "eligibility": {"accept_native_scale_proxy": True,
                                   "accepted_scale_domains": ["all"],
                                   "training_eligibility": {"verified": True, "source": "test"},
                                   "require_review": True}},
        "sample_groups": [{"group_id": "group_1", "sample_ids": [sample_id]}],
        "split_seed": 0,
    }
    payload.update(overrides)
    return payload


def build(bundle, output_root, config):
    return build_wam_dataset(bundle, dict(config, action="build"), output_root)


def eligibility_for(bundle, output_root, config):
    result = build(bundle, output_root, config)
    derived = Path(result["derived_dir"])
    return result, read_json(derived / "eligibility.json"), derived


def reviews_for(eligibility, sample_id, profiles):
    digest = eligibility["samples"][0]["candidate_digest"]
    windows = eligibility["samples"][0]["windows"]
    tasks = eligibility["samples"][0]["tasks"]
    reviews = []
    if "wam_camera_motion_native_v1" in profiles:
        reviews.append({"review_id": "r1", "profile": "wam_camera_motion_native_v1",
                        "decision": "keep", "reviewer": "tester",
                        "candidate_digest": digest, "window_id": windows[0]})
    if "vla_goal3d_native_v1" in profiles:
        reviews.append({"review_id": "r2", "profile": "vla_goal3d_native_v1",
                        "decision": "keep", "reviewer": "tester",
                        "candidate_digest": digest, "task_id": tasks[0]})
    return reviews

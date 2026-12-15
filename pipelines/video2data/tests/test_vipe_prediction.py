"""ViPE artifact modes: default stays pose-only, depth mode is explicit and cached by mode."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from video2data.common.storage.local import atomic_json, inventory, read_json, sha256
from video2data.tasks.alignment.camera_pose_estimate.shared import restore_part
from video2data.tasks.alignment.camera_pose_estimate.vipe import run_logged, vipe_pose
from video2data.tasks.alignment.camera_pose_estimate.vipe_depth_entry import (
    assemble_prediction,
    build_timeline,
    read_native_geometry,
    write_prediction,
)
from video2data.tasks.alignment.camera_pose_estimate.prediction_contract import (
    artifact_mode,
    load_prediction,
    validate_artifact_mode_for_profile,
    vipe_command,
)


def write_test_video(path, width=64, height=48, frames=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (width, height))
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((height, width, 3), index, dtype=np.uint8))
    writer.release()


def test_pose_only_default_is_unchanged(tmp_path):
    model = {"executable": "/opt/vipe/bin/vipe"}
    assert artifact_mode(model) == "pose_only"
    assert artifact_mode({}) == "pose_only"
    assert vipe_command(model, "window.mp4", tmp_path / "out", "pose_only") == [
        "/opt/vipe/bin/vipe", "infer", "window.mp4", "-p", "pose_only",
        "-o", str(tmp_path / "out")]

    depth_model = dict(model, artifact_mode="depth_pose")
    assert artifact_mode(depth_model) == "depth_pose"
    assert vipe_command(depth_model, "window.mp4", tmp_path / "out", "depth_pose") == [
        "/opt/vipe/bin/vipe", "infer", "window.mp4", "-p", "default",
        "-o", str(tmp_path / "out")]

    with pytest.raises(ValueError, match="unknown_vipe_artifact_mode"):
        artifact_mode({"artifact_mode": "depth_pose_long"})
    with pytest.raises(ValueError, match="managed_profile_requires_depth_pose"):
        validate_artifact_mode_for_profile("zero-foundry", model)
    validate_artifact_mode_for_profile("zero-foundry", depth_model)
    with pytest.raises(ValueError, match="managed_profile_requires_depth_pose"):
        validate_artifact_mode_for_profile(
            "zerofoundry-managed-dataset-v1", model)


def test_depth_pose_rejects_pose_only_cache(tmp_path):
    cache = tmp_path / "cache"
    files = cache / "files"
    files.mkdir(parents=True)
    (files / "pose.npz").write_bytes(b"pose")
    atomic_json(cache / "receipt.json", {
        "result": {"execution": "succeeded", "artifact_mode": "pose_only"},
        "files": inventory(files),
    })
    assert restore_part(cache, tmp_path / "out", require_mode="depth_pose") is None
    restored = restore_part(cache, tmp_path / "out_pose", require_mode="pose_only")
    assert restored["artifact_mode"] == "pose_only"

    deficit = cache / "files"
    (deficit / "prediction").mkdir()
    (deficit / "prediction/prediction.json").write_text("{}")
    atomic_json(cache / "receipt.json", {
        "result": {"execution": "succeeded", "artifact_mode": "depth_pose",
                   "prediction_manifest": "prediction/prediction.json",
                   "prediction_manifest_sha256": "f" * 64},
        "files": inventory(files),
    })
    assert restore_part(cache, tmp_path / "out_bad_digest", require_mode="depth_pose") is None


def test_depth_pose_maps_local_frames_to_source_pts():
    pts = np.asarray([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    timeline = build_timeline(2, 5, pts)
    assert timeline["source_frame_indices"].tolist() == [2, 3, 4]
    assert np.allclose(timeline["timestamps"], [0.2, 0.3, 0.4])
    with pytest.raises(ValueError, match="invalid_window_range"):
        build_timeline(3, 3, pts)
    with pytest.raises(ValueError, match="invalid_window_range"):
        build_timeline(-1, 2, pts)

    depth = np.ones((3, 4, 5), dtype=np.float32)
    valid = np.ones((3, 4, 5), dtype=bool)
    poses = np.tile(np.eye(4), (3, 1, 1))
    record = assemble_prediction(depth, valid, poses, None, timeline)
    assert record["source_frame_indices"].tolist() == [2, 3, 4]
    assert np.allclose(record["timestamps"], [0.2, 0.3, 0.4])


def test_missing_or_misaligned_depth_fails():
    timeline = build_timeline(0, 2, [0.0, 0.1])
    with pytest.raises(ValueError, match="depth_frame_count_mismatch"):
        assemble_prediction(np.ones((1, 4, 5)), np.ones((1, 4, 5), dtype=bool),
                            np.eye(4)[None], None, timeline)
    with pytest.raises(ValueError, match="depth_frame_count_mismatch"):
        assemble_prediction(np.ones((2, 4, 5)), np.ones((3, 4, 5), dtype=bool),
                            np.tile(np.eye(4), (2, 1, 1)), None, timeline)


def test_prediction_manifest_carries_optional_image_geometry(tmp_path):
    pts = np.arange(6, dtype=float) * 0.1
    timeline = build_timeline(0, 2, pts)
    receipt = {
        "transform": "full_image_resize",
        "source_size": [48, 64],
        "depth_size": [4, 5],
        "intrinsics_space": "depth_pixels",
        "verified": True,
        "evidence": "adapter resize receipt",
    }

    output = tmp_path / "prediction"
    write_prediction(output, iter([
        (0, np.full((4, 5), 2.0, dtype=np.float32)),
        (1, np.full((4, 5), 3.0, dtype=np.float32))]),
        timeline["timestamps"], timeline["source_frame_indices"],
        np.tile(np.eye(4), (2, 1, 1)), None,
        image_geometry=receipt)
    assert read_json(output / "prediction.json")["image_geometry"] == receipt
    assert load_prediction(output / "prediction.json")["image_geometry"] == receipt

    plain = tmp_path / "plain"
    write_prediction(plain, iter([
        (0, np.full((4, 5), 2.0, dtype=np.float32)),
        (1, np.full((4, 5), 3.0, dtype=np.float32))]),
        timeline["timestamps"], timeline["source_frame_indices"],
        np.tile(np.eye(4), (2, 1, 1)), None)
    assert load_prediction(plain / "prediction.json")["image_geometry"] is None


def test_prediction_writer_writes_neutral_files_and_manifest(tmp_path):
    pts = np.arange(14, dtype=float) * 0.1
    timeline = build_timeline(10, 13, pts)
    frames = [(0, np.full((4, 5), 2.0, dtype=np.float32)),
              (1, np.full((4, 5), np.nan, dtype=np.float32)),
              (2, np.full((4, 5), 3.0, dtype=np.float32))]
    output = tmp_path / "prediction"
    manifest = write_prediction(output, iter(frames), timeline["timestamps"],
                                timeline["source_frame_indices"],
                                np.tile(np.eye(4), (3, 1, 1)), None)
    assert manifest["frames"] == 3
    assert manifest["artifact_mode"] == "depth_pose"
    assert manifest["metric_ground_truth"] is False
    assert manifest["training_exportable"] is True
    assert {row["path"] for row in manifest["files"]} == {"depth.npy", "valid.npy",
                                                          "geometry.npz"}
    depth = np.load(output / "depth.npy")
    assert depth.shape == (3, 4, 5)
    assert np.isnan(depth[1]).all()
    valid = np.load(output / "valid.npy")
    assert valid[1].sum() == 0
    assert valid[0].all()
    stored = read_json(output / "prediction.json")
    assert stored["scale_status"] == "predicted_metric"
    assert stored["valid_fraction"] == pytest.approx(2 / 3)


def test_native_geometry_maps_intrinsics_and_rejects_missing_pose(tmp_path):
    artifacts = tmp_path / "artifacts"
    (artifacts / "pose").mkdir(parents=True)
    (artifacts / "intrinsics").mkdir()
    np.savez(artifacts / "pose" / "clip.npz", data=np.eye(4)[None],
             inds=np.asarray([0]))
    np.savez(artifacts / "intrinsics" / "clip.npz",
             data=np.asarray([[3.0, 4.0, 5.0, 6.0]]), inds=np.asarray([0]))
    camera_to_world, intrinsics = read_native_geometry(artifacts, "clip")
    assert camera_to_world.shape == (1, 4, 4)
    assert intrinsics.tolist() == [[[3.0, 0.0, 5.0], [0.0, 4.0, 6.0], [0.0, 0.0, 1.0]]]
    with pytest.raises(ValueError, match="pose_artifact_missing"):
        read_native_geometry(artifacts, "missing")


def test_run_logged_enforces_timeout_and_reaps_process(tmp_path):
    command = [sys.executable, "-c", "import time; time.sleep(10)"]
    code, timed_out, _ = run_logged(command, tmp_path / "process.log", os.environ.copy(), 0.2)
    assert timed_out is True
    assert code != 0


def test_gpu_entry_drops_adapter_shadow_from_import_path():
    import video2data.tasks.alignment.camera_pose_estimate.vipe_depth_entry as entry
    adapter = Path(entry.__file__).resolve().parent
    sys.path.insert(0, str(adapter))
    entry.drop_adapter_shadow()
    assert all(Path(value or ".").resolve() != adapter for value in sys.path)


def test_prediction_entry_passes_native_vipe_output_root(tmp_path, monkeypatch):
    import video2data.tasks.alignment.camera_pose_estimate.vipe as adapter

    captured = {}

    def fake_run_logged(command, log_path, env, timeout):
        captured["command"] = command
        output = Path(command[command.index("--output") + 1]).parent
        (output / "prediction").mkdir(parents=True, exist_ok=True)
        (output / "prediction/prediction.json").write_text("{}")
        return 0, False, 0.1

    monkeypatch.setattr(adapter, "run_logged", fake_run_logged)
    out = tmp_path / "window_1"
    out.mkdir()
    qc = {"pts": list(np.arange(10, dtype=float) / 10.0)}
    seg = {"window_id": "window_1", "start_frame": 0, "end_frame_exclusive": 3}
    result = adapter.prediction_entry({"sha256": "a" * 64}, seg, qc, out, "clip",
                                      {"executable": "vipe"})
    artifacts = captured["command"][captured["command"].index("--artifacts") + 1]
    assert artifacts == str(out)
    assert artifacts != str(out / "artifacts")
    assert captured["command"][captured["command"].index("--stem") + 1] == "clip"
    assert result["prediction_manifest"] == "window_1/prediction/prediction.json"


def test_depth_pose_shot_end_to_end_with_fake_vipe(tmp_path):
    import json

    from video2data.common.storage.local import atomic_json, sha256
    from video2data.tasks.alignment.camera_pose_estimate.vipe import vipe_pose

    fake = tmp_path / "fake_vipe.py"
    fake.write_text(f"""#!{sys.executable}
import json
import sys
from pathlib import Path
import numpy as np

args = sys.argv
if "--artifacts" in args:
    output = Path(args[args.index("--output") + 1])
    output.mkdir(parents=True, exist_ok=True)
    (output / "prediction.json").write_text("{{}}")
    Path(args[args.index("--artifacts") + 1]).joinpath("entry_args.json").write_text(
        json.dumps(args))
else:
    output = Path(args[args.index("-o") + 1])
    stem = Path(args[args.index("infer") + 1]).stem
    (output / "pose").mkdir(parents=True, exist_ok=True)
    (output / "intrinsics").mkdir(parents=True, exist_ok=True)
    np.savez(output / "pose" / (stem + ".npz"),
             data=np.tile(np.eye(4), (3, 1, 1)), inds=np.arange(3))
    np.savez(output / "intrinsics" / (stem + ".npz"),
             data=np.tile(np.array([320.0, 320.0, 160.0, 120.0]), (3, 1)),
             inds=np.arange(3))
""")
    fake.chmod(0o755)
    video = tmp_path / "video.mp4"
    video.write_bytes(b"")
    weights = tmp_path / "weights.json"
    atomic_json(weights, {"files": [{"path": str(fake), "sha256": sha256(fake)}]})
    folder = tmp_path / "run/artifacts/video_1/vipe"
    folder.mkdir(parents=True)
    qc = {"readable": True, "pts": [0.0, 0.1, 0.2]}
    segments = {"windows": [{"window_id": "window_1", "start_frame": 0,
                             "end_frame_exclusive": 3, "media": "x"}]}
    source = {"kind": "video", "sample_id": "video_1", "sha256": "a" * 64, "path": str(video)}
    config = {"gpu_enabled": True, "vipe": {
        "commit": "fake", "weights_manifest": str(weights),
        "executable": str(fake), "python": str(fake),
        "artifact_mode": "depth_pose", "timeout_seconds": 20,
        "min_free_memory_mb": 0}}
    result = vipe_pose(source, segments, qc, tmp_path, folder, config)
    assert result["execution"] == "succeeded"
    shot = result["shots"][0]
    assert shot["execution"] == "succeeded"
    assert shot["prediction_manifest"] == "window_1/prediction/prediction.json"
    arguments = json.loads((folder / "window_1/entry_args.json").read_text())
    assert arguments[arguments.index("--artifacts") + 1] == str(folder / "window_1")


def test_read_native_depth_prefers_official_package_over_adapter(tmp_path):
    import video2data.tasks.alignment.camera_pose_estimate.vipe_depth_entry as entry

    fake_root = tmp_path / "site"
    (fake_root / "vipe/utils").mkdir(parents=True)
    (fake_root / "vipe/__init__.py").write_text("")
    (fake_root / "vipe/utils/__init__.py").write_text("")
    (fake_root / "vipe/utils/io.py").write_text(
        "def read_depth_artifacts(path):\n    yield 0, 'depth'\n")
    artifacts = tmp_path / "artifacts"
    (artifacts / "depth").mkdir(parents=True)
    (artifacts / "depth/clip.zip").write_bytes(b"")
    original_path = list(sys.path)
    saved_modules = {name: sys.modules.pop(name) for name in list(sys.modules)
                     if name == "vipe" or name.startswith("vipe.")}
    try:
        sys.path.insert(0, str(fake_root))
        sys.path.insert(0, str(Path(entry.__file__).resolve().parent))
        result = list(entry.read_native_depth(artifacts, "clip"))
        assert result == [(0, "depth")]
    finally:
        sys.path[:] = original_path
        for name in list(sys.modules):
            if name == "vipe" or name.startswith("vipe."):
                del sys.modules[name]
        sys.modules.update(saved_modules)


def test_inference_video_scales_full_source(tmp_path):
    from video2data.tasks.alignment.camera_pose_estimate.shared import inference_video
    from video2data.common.io.video import probe

    video = tmp_path / "source.mp4"
    write_test_video(video)  # 64x48, 10 frames
    qc = {"pts": [index / 10 for index in range(10)],
          "stream": {"width": 64, "height": 48}}
    source = {"kind": "video", "path": str(video), "sample_id": "video_1"}
    window = {"window_id": "window_1", "start_frame": 0, "end_frame_exclusive": 10}
    with inference_video(source, window, qc, tmp_path, tmp_path, long_edge=32) as path:
        assert path != video
        stream, pts = probe(path)
    assert (stream["width"], stream["height"]) == (32, 24)
    assert len(pts) == 10


def test_inference_video_keeps_small_full_source(tmp_path):
    from video2data.tasks.alignment.camera_pose_estimate.shared import inference_video

    video = tmp_path / "source.mp4"
    write_test_video(video)
    qc = {"pts": [index / 10 for index in range(10)],
          "stream": {"width": 64, "height": 48}}
    source = {"kind": "video", "path": str(video), "sample_id": "video_1"}
    window = {"window_id": "window_1", "start_frame": 0, "end_frame_exclusive": 10}
    with inference_video(source, window, qc, tmp_path, tmp_path, long_edge=128) as path:
        assert path == video


def test_inference_video_does_not_scale_legacy_segment(tmp_path):
    from video2data.tasks.alignment.camera_pose_estimate.shared import inference_video

    legacy = tmp_path / "legacy.mp4"
    legacy.write_bytes(b"legacy")
    with inference_video({"kind": "video", "path": "unused.mp4"}, {"media": "legacy.mp4"},
                         {"pts": [0.0]}, tmp_path, tmp_path, long_edge=32) as path:
        assert path == legacy


def make_vipe_gpu_case(tmp_path, delays=None, fail_window=None):
    fake = tmp_path / "fake_vipe.py"
    fake.write_text(f"""#!{sys.executable}
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

delays = json.loads(r'''{json.dumps(delays or {})}''')
fail_window = json.loads(r'''{json.dumps(fail_window)}''')
arguments = sys.argv
source = Path(arguments[arguments.index("infer") + 1])
output = Path(arguments[arguments.index("-o") + 1])
output.mkdir(parents=True, exist_ok=True)
capture = cv2.VideoCapture(str(source))
count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
shape = dict(count=count, width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
             height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
capture.release()
(output / "shape.json").write_text(json.dumps(shape))
(output / "gpu.txt").write_text(os.environ["CUDA_VISIBLE_DEVICES"])
time.sleep(delays.get(output.name, 0))
if output.name == fail_window:
    sys.exit(3)
(output / "pose").mkdir(parents=True, exist_ok=True)
(output / "intrinsics").mkdir()
np.savez(output / "pose" / (source.stem + ".npz"),
         data=np.tile(np.eye(4), (count, 1, 1)), inds=np.arange(count))
np.savez(output / "intrinsics" / (source.stem + ".npz"),
         data=np.tile(np.array([320.0, 320.0, 160.0, 120.0]), (count, 1)),
         inds=np.arange(count))
""")
    fake.chmod(0o755)
    video = tmp_path / "video.mp4"
    write_test_video(video)
    weights = tmp_path / "weights.json"
    atomic_json(weights, {"files": [{"path": str(fake), "sha256": sha256(fake)}]})
    source = {"kind": "video", "sample_id": "video_1", "sha256": "a" * 64,
              "path": str(video)}
    windows = {"windows": [
        {"window_id": "window_1", "start_frame": 0, "end_frame_exclusive": 5},
        {"window_id": "window_2", "start_frame": 5, "end_frame_exclusive": 10},
    ]}
    qc = {"readable": True, "pts": [index / 10 for index in range(10)],
          "stream": {"width": 64, "height": 48}}
    config = {"gpu_enabled": True, "vipe": {
        "commit": "fake", "weights_manifest": str(weights),
        "executable": str(fake), "python": str(fake),
        "artifact_mode": "pose_only", "gpus": [0, 1], "workers_per_gpu": 1,
        "inference_long_edge": 32, "timeout_seconds": 20,
        "min_free_memory_mb": 0}}
    folder = tmp_path / "run/artifacts/video_1/vipe"
    folder.mkdir(parents=True)
    return source, windows, qc, config, folder


def read_gpu(folder, window_id):
    return (folder / window_id / "gpu.txt").read_text()


def test_vipe_pose_distributes_windows_across_gpus(tmp_path):
    source, windows, qc, config, folder = make_vipe_gpu_case(tmp_path)
    result = vipe_pose(source, windows, qc, tmp_path, folder, config)
    assert result["execution"] == "succeeded"
    assert result["gpu_ids"] == [0, 1]
    assert {read_gpu(folder, "window_1"), read_gpu(folder, "window_2")} == {"0", "1"}
    assert [shot["analysis_window_id"] for shot in result["shots"]] == ["window_1", "window_2"]
    shape = read_json(folder / "window_1" / "shape.json")
    invocation = read_json(folder / "window_1" / "invocation.json")
    assert (shape["width"], shape["height"]) == (32, 24)
    assert invocation["inference_long_edge"] == 32


def test_vipe_pose_preserves_order_with_out_of_order_completion(tmp_path):
    source, windows, qc, config, folder = make_vipe_gpu_case(
        tmp_path, delays={"window_1": 0.3, "window_2": 0.05})
    result = vipe_pose(source, windows, qc, tmp_path, folder, config)
    assert result["execution"] == "succeeded"
    assert [shot["analysis_window_id"] for shot in result["shots"]] == ["window_1", "window_2"]


def test_vipe_pose_marks_one_failed_window(tmp_path):
    source, windows, qc, config, folder = make_vipe_gpu_case(tmp_path, fail_window="window_2")
    result = vipe_pose(source, windows, qc, tmp_path, folder, config)
    assert result["execution"] == "failed"
    assert result["shots"][0]["execution"] == "succeeded"
    assert result["shots"][1]["execution"] == "failed"
    assert result["successful_segments"] == 1


def test_vipe_pose_rejects_auto_gpus(tmp_path):
    source, windows, qc, config, folder = make_vipe_gpu_case(tmp_path)
    config["vipe"]["min_free_memory_mb"] = 4096
    config["vipe"]["gpus"] = "auto"
    with pytest.raises(ValueError, match="invalid_vipe_gpus"):
        vipe_pose(source, windows, qc, tmp_path, folder, config)
    assert not (folder / "window_1" / "gpu.txt").exists()


def test_vipe_pose_fails_before_running_when_gpu_memory_low(tmp_path, monkeypatch):
    source, windows, qc, config, folder = make_vipe_gpu_case(tmp_path)
    config["vipe"].update({"gpus": [0, 1], "min_free_memory_mb": 6000})
    monkeypatch.setattr("video2data.deploy.models.gpu_devices.detect_gpu_ids",
                        lambda environment=None: [0, 1])
    monkeypatch.setattr("video2data.deploy.models.gpu_devices.detect_gpu_memory",
                        lambda environment=None: {
                            0: {"total_mb": 8192, "free_mb": 1000},
                            1: {"total_mb": 40960, "free_mb": 26105}})
    with pytest.raises(ValueError, match="insufficient_gpu_memory"):
        vipe_pose(source, windows, qc, tmp_path, folder, config)
    assert not (folder / "window_1" / "gpu.txt").exists()
    assert not (folder / "window_2" / "gpu.txt").exists()


def test_vipe_pose_records_gpu_memory_when_check_enabled(tmp_path, monkeypatch):
    source, windows, qc, config, folder = make_vipe_gpu_case(tmp_path)
    config["vipe"]["min_free_memory_mb"] = 4096
    memory = {0: {"total_mb": 8192, "free_mb": 7000},
              1: {"total_mb": 40960, "free_mb": 26105}}
    monkeypatch.setattr("video2data.deploy.models.gpu_devices.detect_gpu_ids",
                        lambda environment=None: [0, 1])
    monkeypatch.setattr("video2data.deploy.models.gpu_devices.detect_gpu_memory",
                        lambda environment=None: memory)
    result = vipe_pose(source, windows, qc, tmp_path, folder, config)
    assert result["execution"] == "succeeded"
    assert result["gpu_memory"] == memory
    assert list(result["gpu_memory"]) == [0, 1]


def test_vipe_pose_allows_two_workers_on_one_gpu(tmp_path):
    source, windows, qc, config, folder = make_vipe_gpu_case(tmp_path)
    config["vipe"].update({"gpus": [0], "workers_per_gpu": 2})
    result = vipe_pose(source, windows, qc, tmp_path, folder, config)
    assert result["execution"] == "succeeded"
    assert {read_gpu(folder, "window_1"), read_gpu(folder, "window_2")} == {"0"}

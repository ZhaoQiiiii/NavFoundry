"""ViPE artifact modes: default stays pose-only, depth mode is explicit and cached by mode."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from common.storage.local import atomic_json, inventory, read_json
from drone_pipeline.tasks.alignment.camera_pose_estimate.shared import restore_part
from drone_pipeline.tasks.alignment.camera_pose_estimate.vipe import run_logged
from drone_pipeline.tasks.alignment.camera_pose_estimate.vipe_depth_entry import (
    assemble_prediction,
    build_timeline,
    read_native_geometry,
    write_prediction,
)
from drone_pipeline.tasks.conversion.dataset_export.phase1_contract import (
    artifact_mode,
    validate_artifact_mode_for_profile,
    vipe_command,
)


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
        validate_artifact_mode_for_profile("zerofoundry-managed-dataset-v1", model)
    validate_artifact_mode_for_profile("zerofoundry-managed-dataset-v1", depth_model)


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
    import drone_pipeline.tasks.alignment.camera_pose_estimate.vipe_depth_entry as entry
    adapter = Path(entry.__file__).resolve().parent
    sys.path.insert(0, str(adapter))
    entry.drop_adapter_shadow()
    assert all(Path(value or ".").resolve() != adapter for value in sys.path)


def test_prediction_entry_passes_native_vipe_output_root(tmp_path, monkeypatch):
    import drone_pipeline.tasks.alignment.camera_pose_estimate.vipe as adapter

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

    from common.storage.local import atomic_json, sha256
    from drone_pipeline.tasks.alignment.camera_pose_estimate.vipe import vipe_pose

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
        "artifact_mode": "depth_pose", "timeout_seconds": 20}}
    result = vipe_pose(source, segments, qc, tmp_path, folder, config)
    assert result["execution"] == "succeeded"
    shot = result["shots"][0]
    assert shot["execution"] == "succeeded"
    assert shot["prediction_manifest"] == "window_1/prediction/prediction.json"
    arguments = json.loads((folder / "window_1/entry_args.json").read_text())
    assert arguments[arguments.index("--artifacts") + 1] == str(folder / "window_1")


def test_read_native_depth_prefers_official_package_over_adapter(tmp_path):
    import drone_pipeline.tasks.alignment.camera_pose_estimate.vipe_depth_entry as entry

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

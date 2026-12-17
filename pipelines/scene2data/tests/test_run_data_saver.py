import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
COLLECTION_ROOT = REPO_ROOT / "pipelines/scene2data"
RUN_DATA_SAVER = COLLECTION_ROOT / "runtime/utils/run_data_saver.sh"
CONFIG_SH = COLLECTION_ROOT / "config.sh"
UTILS = COLLECTION_ROOT / "runtime/utils"
DATA_COLLECTION = COLLECTION_ROOT / "tools/data_collection"

MINIMAL_CONFIG = """
profile: zero-foundry-collection
container: {name: zero-foundry, visualization_mode: "off", image: zero-foundry:scene2data, renderer_image: robokit:latest}
paths: {datasets_dir: "__DATASETS_DIR__", data_output_dir: ""}
dataset: {name: InteriorGS, target_scene: "", target_type: point}
preprocess:
  denoise: {max_size: 3.0, min_opacity: 0.1, sor_neighbors: 20, sor_std_ratio: 2.0}
collection: {max_scenes: 1, lidar_render_enabled: true}
task: {groups: 1, targets: 1}
"""

FAKE_SAVER = r'''
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ["FAKE_TOOLS"])
from sample_buffer import SampleBuffer

output_dir = Path(sys.argv[-1])
output_dir.mkdir(parents=True, exist_ok=True)
stage = os.environ.get("FAKE_SAVER_FAIL_STAGE", "")
frames = int(os.environ.get("FAKE_SAVER_FRAMES", "2"))
record_color = os.environ.get("FAKE_RECORD_COLOR") == "1"

if frames > 0:
    if stage in ("depth", "trajectory", "timestamps"):
        if stage != "depth":
            np.save(output_dir / "depth.npy",
                    np.full((frames, 4, 5), 2.5, dtype=np.float32))
        if record_color:
            np.save(output_dir / "rgb.npy",
                    np.zeros((frames, 4, 5, 3), dtype=np.uint8))
        if stage != "trajectory":
            np.savez(
                output_dir / "trajectory.npz",
                p=np.zeros((frames, 3), dtype=np.float64),
                v=np.zeros((frames, 3), dtype=np.float64),
                a=np.zeros((frames, 3), dtype=np.float64),
                j=np.zeros((frames, 3), dtype=np.float64),
                q=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                          (frames, 1)))
        if stage != "timestamps":
            np.save(output_dir / "timestamps.npy",
                    np.arange(frames, dtype=np.float64) / 30.0)
    else:
        buffer = SampleBuffer(record_color, True)
        for index in range(frames):
            buffer.append_frame(
                (np.zeros((4, 5, 3), dtype=np.uint8) if record_color else None),
                np.full((4, 5), 2500, dtype=np.uint16),
                index / 30.0,
                state=(0.0,) * 12,
                quat=(1.0, 0.0, 0.0, 0.0))
        buffer.finalize(output_dir)

if stage == "meta":
    raise SystemExit(3)
(output_dir / "meta.json").write_text(json.dumps({
    "camera": {
        "frame_id": "camera", "width": 5, "height": 4,
        "K": [1.0, 0.0, 2.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0], "D": [0.0] * 5,
        "R": np.eye(3).reshape(-1).tolist(),
        "P": [1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "pitch_deg": 0.0, "pitch_source": "identity_extrinsics",
        "intrinsics_source": "meta_camera", "body_extrinsics": None},
    "depth_scale_m": 1.0, "depth_invalid_value": "nan",
    "timestamps_unit": "seconds", "time_sampling": "uniform",
    "fps": 30.0 if frames > 1 else None,
    "state_frame": "world",
    "coordinate_domain": "scene:InteriorGS/scene_a",
    "pose_subject": "body", "subject_axes": "unspecified",
    "reference_axes": "unspecified", "orientation_order": "wxyz",
    "orientation_semantics": "reference_from_subject",
    "scale_status": "simulator_metric",
    "ground_truth_fields": ["depth", "p", "v", "q"],
    "state_sources": {"p": "simulator_odom", "v": "simulator_odom",
                      "q": "simulator_odom", "a": "finite_difference",
                      "j": "finite_difference"},
    "world_from_sequence": np.eye(4).tolist()}))
if stage == "goal":
    raise SystemExit(3)
raise SystemExit(int(os.environ.get("FAKE_SAVER_RC", "0")))
'''

FAKE_PYTHON = """#!/bin/bash
for arg in "$@"; do
    case "$arg" in
        *data_saver.py)
            exec env FAKE_SAVER_RC="${FAKE_SAVER_RC:-0}" \\
                FAKE_SAVER_FRAMES="${FAKE_SAVER_FRAMES:-2}" \\
                FAKE_SAVER_FAIL_STAGE="${FAKE_SAVER_FAIL_STAGE:-}" \\
                FAKE_RECORD_COLOR="${FAKE_RECORD_COLOR:-0}" \\
                FAKE_TOOLS="${FAKE_TOOLS_LOCAL}" \\
                REAL_PYTHON_BIN FAKE_SAVER_SCRIPT "$@"
            ;;
    esac
done
exec REAL_PYTHON_BIN "$@"
"""

SITECUSTOMIZE = """
import os
import time

_real_replace = os.replace


def _replace(src, dst, *args, **kwargs):
    if str(dst).endswith("record.json"):
        marker = os.environ.get("RECORD_BLOCK_MARKER", "")
        release = os.environ.get("RECORD_RELEASE_FILE", "")
        if marker:
            with open(marker, "w", encoding="utf-8") as handle:
                handle.write("blocked")
            deadline = time.time() + 30
            while release and not os.path.exists(release) \\
                    and time.time() < deadline:
                time.sleep(0.05)
    return _real_replace(src, dst, *args, **kwargs)


os.replace = _replace
"""


class DataSaverWrapperHarness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.collection = self.root / "pipelines/scene2data"
        runtime_utils = self.collection / "runtime/utils"
        configs = self.collection / "configs"
        tools = self.collection / "tools/data_collection"
        for path in (runtime_utils, configs, tools):
            path.mkdir(parents=True, exist_ok=True)

        shutil.copyfile(RUN_DATA_SAVER, runtime_utils / "run_data_saver.sh")
        shutil.copyfile(CONFIG_SH, self.collection / "config.sh")
        for name in ("config_loader.py", "collection_config.py",
                     "read_config.py"):
            shutil.copyfile(UTILS / name, runtime_utils / name)
        for name in ("sample_buffer.py", "sample_summary.py",
                     "stamp_gate.py", "capture_config.py", "resample.py"):
            shutil.copyfile(DATA_COLLECTION / name, tools / name)

        self.config_path = configs / "base.yaml"
        self.config_path.write_text(
            MINIMAL_CONFIG.replace(
                "__DATASETS_DIR__", str(self.root / "datasets")),
            encoding="utf-8")

        venv_bin = self.collection / ".venv/bin"
        venv_bin.mkdir(parents=True)
        (venv_bin / "python3").symlink_to(sys.executable)

        self.fake_saver = self.root / "fake_saver.py"
        self.fake_saver.write_text(FAKE_SAVER, encoding="utf-8")

        self.bin = self.root / "bin"
        self.bin.mkdir()
        fake_python = self.bin / "python3"
        fake_python.write_text(
            FAKE_PYTHON
            .replace("REAL_PYTHON_BIN", sys.executable)
            .replace("FAKE_SAVER_SCRIPT", str(self.fake_saver)),
            encoding="utf-8")
        fake_python.chmod(0o755)

        self.sample = self.root / "collect_data/1"

    def tearDown(self):
        self.tmp.cleanup()

    def wrapper_env(self, frames=2, record_color=False, saver_rc=0,
                    fail_stage="", extra_env=None):
        env = os.environ.copy()
        env.update({
            "PATH": f"{self.bin}:{env.get('PATH', '')}",
            "COLLECTION_CONFIG": str(self.config_path),
            "FAKE_TOOLS_LOCAL": str(self.collection / "tools/data_collection"),
            "FAKE_SAVER_FRAMES": str(frames),
            "FAKE_SAVER_RC": str(saver_rc),
            "FAKE_SAVER_FAIL_STAGE": fail_stage,
            "FAKE_RECORD_COLOR": "1" if record_color else "0",
            "RECORD_COLOR": "True" if record_color else "False",
            "RECORD_DEPTH": "True",
            "DATASET_NAME": "InteriorGS",
            "TARGET_SCENE_NAME": "scene_a",
            "TARGET_TYPE": "point",
            "COLLECTION_GROUP_ID": "1",
            "COLLECTION_TARGET_INDEX": "1",
            "V_CMD_MPS": "3.0",
            "COLLECTION_RENDERER": "gsplat",
            "COLLECTION_SIMULATOR": "perfect_drone",
        })
        if extra_env:
            env.update(extra_env)
        return env

    def wrapper_command(self):
        return ["bash",
                str(self.collection / "runtime/utils/run_data_saver.sh"),
                str(self.root / "collect_data")]

    def run_wrapper(self, **kwargs):
        return subprocess.run(
            self.wrapper_command(),
            env=self.wrapper_env(**kwargs),
            capture_output=True, text=True,
        )

    def start_wrapper(self, **kwargs):
        return subprocess.Popen(
            self.wrapper_command(),
            env=self.wrapper_env(**kwargs),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            start_new_session=True,
        )


class RunDataSaverTests(DataSaverWrapperHarness):
    def test_record_json_written(self):
        result = self.run_wrapper()
        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads((self.sample / "record.json").read_text())
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["schema"], "zero-foundry/sequence")
        self.assertEqual(record["frames"], 2)
        self.assertEqual(record["depth_frames"], 2)
        self.assertIs(record["record_depth"], True)
        self.assertEqual(record["target_type"], "point")
        self.assertGreater(record["created_at_ns"], 0)
        self.assertFalse((self.sample / "saver_result.json").exists())
        self.assertFalse((self.sample / "README.txt").exists())

    def test_record_json_is_pretty_printed(self):
        result = self.run_wrapper()
        self.assertEqual(result.returncode, 0, result.stderr)
        text = (self.sample / "record.json").read_text()
        self.assertTrue(text.startswith("{\n"))
        self.assertTrue(text.endswith("\n"))
        self.assertGreater(text.count("\n"), 10)

    def test_record_status_failed_when_sample_invalid(self):
        result = self.run_wrapper(frames=0)
        record = json.loads((self.sample / "record.json").read_text())
        self.assertEqual(record["status"], "failed")
        self.assertNotEqual(result.returncode, 0)

    def test_record_has_complete_flow_fields(self):
        result = self.run_wrapper()
        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads((self.sample / "record.json").read_text())
        self.assertEqual(record["dataset"], "InteriorGS")
        self.assertEqual(record["scene"], "scene_a")
        self.assertEqual(record["group_id"], "1")
        self.assertEqual(record["target_index"], 1)
        self.assertEqual(record["sequence_id"], "g001_t001")
        self.assertIsInstance(record["target_index"], int)
        self.assertEqual(record["v_cmd_mps"], 3.0)
        self.assertEqual(record["renderer"], "gsplat")
        self.assertEqual(record["simulator"], "perfect_drone")
        self.assertEqual(record["config"]["path"], str(self.config_path))
        self.assertEqual(
            record["config"]["sha256"],
            hashlib.sha256(self.config_path.read_bytes()).hexdigest())
        self.assertEqual(record["rgb_frames"], 0)
        self.assertIs(record["record_color"], False)
        self.assertEqual(record["exit_code"], 0)

    def test_missing_target_index_is_rejected(self):
        result = self.run_wrapper(
            extra_env={"COLLECTION_TARGET_INDEX": ""})
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.sample / "record.json").exists())

    def test_nonzero_saver_rc_fails_publish(self):
        result = self.run_wrapper(saver_rc=2)
        self.assertNotEqual(result.returncode, 0)
        record = json.loads((self.sample / "record.json").read_text())
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["exit_code"], 2)

    def test_failure_stages_never_publish_ok(self):
        for stage in ("depth", "trajectory", "timestamps", "meta", "goal"):
            with self.subTest(stage=stage):
                shutil.rmtree(self.root / "collect_data",
                              ignore_errors=True)
                result = self.run_wrapper(fail_stage=stage)
                self.assertNotEqual(result.returncode, 0)
                record = json.loads(
                    (self.sample / "record.json").read_text())
                self.assertEqual(record["status"], "failed")

    def test_depth_override_rejected(self):
        result = self.run_wrapper(extra_env={"RECORD_DEPTH": "False"})
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.sample / "record.json").exists())

    def test_record_publish_is_atomic(self):
        site = self.root / "site"
        site.mkdir()
        (site / "sitecustomize.py").write_text(SITECUSTOMIZE,
                                               encoding="utf-8")
        marker = self.root / "record_blocked"
        release = self.root / "record_release"
        proc = self.start_wrapper(extra_env={
            "RECORD_BLOCK_MARKER": str(marker),
            "RECORD_RELEASE_FILE": str(release),
            "PYTHONPATH": str(site),
        })
        deadline = time.time() + 20
        while not marker.exists() and time.time() < deadline:
            time.sleep(0.05)
        self.assertTrue(marker.exists())
        self.assertFalse((self.sample / "record.json").exists())
        release.write_text("go", encoding="utf-8")
        _, stderr = proc.communicate(timeout=30)
        self.assertEqual(proc.returncode, 0, stderr)
        record = json.loads((self.sample / "record.json").read_text())
        self.assertEqual(record["status"], "ok")

    def test_killed_publisher_leaves_no_ok(self):
        site = self.root / "site"
        site.mkdir()
        (site / "sitecustomize.py").write_text(SITECUSTOMIZE,
                                               encoding="utf-8")
        marker = self.root / "record_blocked"
        proc = self.start_wrapper(extra_env={
            "RECORD_BLOCK_MARKER": str(marker),
            "RECORD_RELEASE_FILE": str(self.root / "record_release"),
            "PYTHONPATH": str(site),
        })
        deadline = time.time() + 20
        while not marker.exists() and time.time() < deadline:
            time.sleep(0.05)
        self.assertTrue(marker.exists())
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.communicate(timeout=30)
        record_path = self.sample / "record.json"
        self.assertFalse(record_path.exists())


if __name__ == "__main__":
    unittest.main()

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from wam_dataset.contract import (  # noqa: E402
    ContractError,
    PROFILE,
    SCHEMA_VERSION,
    load_batch,
    validate_dataset,
)

F = 100
S = 3
K = 2
H = 96
W = 160
WINDOW = 9
STRIDE = 6
OFFSETS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ContractTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "export"

    def tearDown(self):
        self.tmp.cleanup()

    def write_dataset(self, *, profile=PROFILE, phase2=True,
                      phase2_declared=None, nan_at=None, k=K):
        clip_dir = self.root / "clips" / "clip_001"
        clip_dir.mkdir(parents=True)

        depth = np.linspace(
            0.0, 0.5, F * H * W, dtype=np.float32).reshape(F, H, W)
        if nan_at is not None:
            depth[nan_at] = np.nan
        depth_path = clip_dir / "depth.npy"
        np.save(depth_path, depth)

        frame_indices = np.stack([
            i * STRIDE + np.arange(WINDOW) * STRIDE for i in range(S)
        ]).astype(np.int64)
        timestamps = (frame_indices / 30.0).astype(np.float64)
        state_goal = (
            np.arange(S * 25, dtype=np.float32).reshape(S, 25) + 0.25)
        sample_ids = np.array(
            ["sample_%03d" % i for i in range(S)], dtype="U16")
        samples_path = clip_dir / "samples.npz"
        np.savez(
            samples_path,
            sample_ids=sample_ids,
            frame_indices=frame_indices,
            timestamps=timestamps,
            state_goal=state_goal,
        )

        files = {
            "clips/clip_001/depth.npy": sha256_file(depth_path),
            "clips/clip_001/samples.npz": sha256_file(samples_path),
        }
        clip = {
            "clip_id": "clip_001",
            "depth": "clips/clip_001/depth.npy",
            "samples": "clips/clip_001/samples.npz",
            "F": F,
            "S": S,
            "K": 0,
            "source_recording_id": "rec_001",
            "scene_id": "scene_001",
            "split": "train",
        }

        if phase2:
            sample_indices = np.array([0, 2], dtype=np.int64)[:k]
            v_cmd = np.array([6.0, 4.0], dtype=np.float32)[:k]
            action_free = np.stack([
                np.full((5, 3), float(i + 1), dtype=np.float32)
                for i in range(k)
            ])
            prev_ctrl = np.stack([
                np.full((8, 3), float(i + 10), dtype=np.float32)
                for i in range(k)
            ])
            prev_available = np.array([True, False], dtype=np.bool_)[:k]
            prev_ctrl[~prev_available] = 0.0
            phase2_path = clip_dir / "phase2_samples.npz"
            np.savez(
                phase2_path,
                sample_indices=sample_indices,
                v_cmd=v_cmd,
                action_free=action_free,
                prev_ctrl=prev_ctrl,
                prev_available=prev_available,
            )
            files["clips/clip_001/phase2_samples.npz"] = sha256_file(
                phase2_path)
            clip["phase2_samples"] = "clips/clip_001/phase2_samples.npz"
            clip["K"] = k
        clip["files"] = files

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "profile": profile,
            "model": {
                "depth_height": H,
                "depth_width": W,
                "window_frames": WINDOW,
                "window_offsets_s": OFFSETS,
                "action_degree": 7,
                "action_horizon_s": 1.6,
                "action_free_points": 5,
                "state_goal_dim": 25,
            },
            "conventions": {
                "depth": "clip(depth_m/20,0,1)",
                "state_frame": "body",
                "quat_order": "wxyz",
                "goal": "task_goal",
            },
            "phases": {
                "1": True,
                "2": phase2 if phase2_declared is None else phase2_declared,
            },
            "clips": [clip],
        }
        (self.root / "dataset.json").write_text(
            json.dumps(manifest), encoding="utf-8")
        return manifest


class WamContractTests(ContractTestBase):
    def test_phase1_shapes(self):
        self.write_dataset()
        batch = load_batch(
            self.root, "clip_001", [0, 1], phase=1)
        self.assertEqual(batch["depth"].shape, (2, 9, 1, 96, 160))
        self.assertEqual(batch["depth"].dtype, np.float32)
        self.assertEqual(batch["state_goal"].shape, (2, 25))
        self.assertEqual(batch["state_goal"].dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(batch["depth"])))

    def test_phase2_join(self):
        self.write_dataset()
        batch = load_batch(
            self.root, "clip_001", [1, 0], phase=2)
        samples = np.load(self.root / "clips/clip_001/samples.npz")
        phase2 = np.load(self.root / "clips/clip_001/phase2_samples.npz")

        # Phase-2 row 1 refers to Phase-1 row 2, row 0 refers to row 0.
        expected_samples = np.array([2, 0], dtype=np.int64)
        self.assertEqual(
            batch["sample_ids"].tolist(),
            samples["sample_ids"][expected_samples].tolist())
        np.testing.assert_allclose(
            batch["state_goal"], samples["state_goal"][expected_samples])
        np.testing.assert_allclose(
            batch["action_free"], phase2["action_free"][[1, 0]])
        np.testing.assert_allclose(
            batch["v_cmd"], phase2["v_cmd"][[1, 0]])
        np.testing.assert_array_equal(
            batch["prev_available"], phase2["prev_available"][[1, 0]])

    def test_reject_bad_indices_and_nan(self):
        self.write_dataset()
        for bad in ([-1], [S], [0, 0], [True], [0.5]):
            with self.subTest(indices=bad):
                with self.assertRaises(ContractError):
                    load_batch(self.root, "clip_001", bad, phase=1)

        nan_root = Path(self.tmp.name) / "nan_export"
        self.root = nan_root
        self.write_dataset(nan_at=(0, 0, 0))
        with self.assertRaisesRegex(ContractError, "finite|nan"):
            validate_dataset(nan_root)

    def test_reject_wrong_profile(self):
        self.write_dataset(profile="some-other-profile")
        with self.assertRaisesRegex(ContractError, "profile"):
            validate_dataset(self.root)

    def test_relocated_dataset(self):
        self.write_dataset()
        moved = Path(self.tmp.name) / "relocated"
        shutil.copytree(self.root, moved)
        manifest = validate_dataset(moved)
        self.assertEqual(manifest["schema_version"], SCHEMA_VERSION)
        batch = load_batch(moved, "clip_001", [0], phase=1)
        self.assertEqual(batch["depth"].shape, (1, 9, 1, 96, 160))

    def test_phase2_not_declared_when_empty(self):
        self.write_dataset(phase2=False, phase2_declared=True)
        with self.assertRaisesRegex(ContractError, "phase2"):
            validate_dataset(self.root)

        empty_root = Path(self.tmp.name) / "empty_phase2"
        self.root = empty_root
        self.write_dataset(phase2=False, phase2_declared=False)
        with self.assertRaisesRegex(ContractError, "phase2"):
            load_batch(empty_root, "clip_001", [0], phase=2)


if __name__ == "__main__":
    unittest.main()

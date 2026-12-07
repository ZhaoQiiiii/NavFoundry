"""Dense CPU mode keeps renderer bytes and ordered publication unchanged."""
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from video2data.common.storage.local import sha256
from video2data.wyl_pipeline import (OrderedDenseDispatcher, dense_worker_init,
    prepare_and_render_frame, prepare_point_arrays, render_arguments, render_chunk, vendor_imports)
from video2data.voxel_exact import voxel_downsample as packed_voxel


class WylDenseTests(unittest.TestCase):
    def test_exact_voxel_boundaries_fallback_and_original_order(self):
        original = vendor_imports()["voxel_downsample"]
        cases = [
            (np.array([[-1.3, -2.1, -0.1, 1], [-1.31, -2.11, -0.11, 2], [0.1, 0.3, 0.5, 3]], dtype=np.float32), 0.08),
            (np.array([[1, 2, 3, 7], [1, 2, 3, 99], [2, 3, 4, 2]], dtype=np.float32), 0.08),
            (np.array([[-1e8, -1e8, -1e8, 0], [1e8, 1e8, 1e8, 1], [0, 0, 0, 2]], dtype=np.float64), 0.08),
            (np.array([[-2**62, 0, 0, 0], [2**62, 0, 0, 1]], dtype=np.float64), 1.0),
            (np.array([[-0.08, 0, 0, 0], [-0.08000001, 0, 0, 1], [0.08, 0, 0, 2]], dtype=np.float32), 0.08),
            (np.array([[1, 2, 3, np.nan], [1, 2, 3, 4]], dtype=np.float32), 0.08),
            (np.empty((0, 4), dtype=np.float32), 0.08),
        ]
        for index, (points, size) in enumerate(cases):
            with self.subTest(case=index):
                info = {}; actual = packed_voxel(points, size, info)
                expected = original(points, size)
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.tobytes(), expected.tobytes())
                if index in (2, 3):
                    self.assertEqual(info["method"], "original_axis_unique_overflow_fallback")
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                packed_voxel(np.array([[value, 1, 2, 3]]), 0.08)
        with self.assertRaisesRegex(ValueError, "outside_int64"):
            packed_voxel(np.array([[1e30, 1, 2, 3]]), 0.08)

    def test_out_of_order_results_commit_only_contiguous_prefix(self):
        class ControlledExecutor:
            def __init__(self): self.futures = []
            def submit(self, function, *args):
                future = Future(); self.futures.append(future); return future
        executor, committed = ControlledExecutor(), []
        dispatcher = OrderedDenseDispatcher(executor, lambda row: committed.append(row["frame_index"]))
        for index in range(3): dispatcher.submit(index, None)
        executor.futures[1].set_result({"frame_index": 1})
        executor.futures[2].set_result({"frame_index": 2})
        dispatcher.collect()
        self.assertEqual(committed, [])
        self.assertEqual(set(dispatcher.buffer), {1, 2})
        executor.futures[0].set_result({"frame_index": 0})
        dispatcher.finish()
        self.assertEqual(committed, [0, 1, 2])

    def test_pending_plus_out_of_order_buffer_are_bounded(self):
        committed = []
        def delayed(index):
            time.sleep(0.06 if index == 0 else 0.001)
            return {"frame_index": index}
        with ThreadPoolExecutor(max_workers=2) as executor:
            dispatcher = OrderedDenseDispatcher(executor, lambda row: committed.append(row["frame_index"]), max_pending=2)
            for index in range(8): dispatcher.submit(index, delayed, index)
            dispatcher.finish()
        self.assertEqual(committed, list(range(8)))
        self.assertLessEqual(dispatcher.maximum_outstanding, 2)
        self.assertEqual(dispatcher.next_index, 8)

    def test_wrong_frame_and_worker_failure_are_not_silently_skipped(self):
        class CompletedExecutor:
            def submit(self, function, *args):
                future = Future(); future.set_result({"frame_index": 8}); return future
        dispatcher = OrderedDenseDispatcher(CompletedExecutor(), lambda row: None)
        dispatcher.submit(0, None)
        with self.assertRaisesRegex(ValueError, "frame_identity"):
            dispatcher.finish()
        with self.assertRaises(ValueError):
            OrderedDenseDispatcher(CompletedExecutor(), lambda row: None, max_pending=5)

    def test_spawn_worker_matches_serial_pixels_depth_and_source_mapping(self):
        rng = np.random.default_rng(19)
        chunks = [np.column_stack((rng.uniform(1, 9, 1000), rng.uniform(-3, 3, 1000),
                                  rng.uniform(-2, 2, 1000), rng.uniform(0, 120, 1000))).astype(np.float32)
                  for _ in range(2)]
        parameters = {"voxel_size": 0.08, "max_render_points": 120000}
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary); serial = base / "serial"; parallel = base / "parallel"
            serial.mkdir(); parallel.mkdir()
            args = vars(render_arguments(serial))
            spec = {"frame_index": 0, "source_asset_id": "cloud_asset", "episode_id": "episode",
                "header_ns": 1773374985156059504, "record_ns": 1773374985157059504,
                "source_message_index": 1, "topic": "/cloud_registered", "frame_id": "world",
                "contributing_clouds": [{"source_message_index": i, "header_ns": 1773374985056059504 + i * 100000000}
                                         for i in range(2)],
                "odom_source": {"source_asset_id": "odom_asset", "header_ns": 1773374985155059504,
                                "record_ns": 1773374985156059504, "message_index": 3},
                "alignment": {"uses_future_odom": False},
                "pose": {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1],
                         "body_forward_axis": "x", "world_up_axis": "z"},
                "trajectory": [{"position": [0, 0, 0], "header_ns": 1773374985155059504}],
                "causal_window": {"uses_future_cloud": False},
                "prepared_path": str(base / "serial-prepared.npz")}
            expected_spec = deepcopy(spec)
            expected_spec.update(prepare_point_arrays(chunks, spec["prepared_path"], parameters))
            expected = render_chunk([expected_spec], serial, args, "same-input")[0]
            child_spec = deepcopy(spec); child_spec["prepared_path"] = str(base / "worker-prepared.npz")
            keys = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
            before = {key: os.environ.get(key) for key in keys}
            try:
                dense_worker_init()
                with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn"), initializer=dense_worker_init) as executor:
                    results = []
                    for implementation in ("vendor_axis_unique", "packed_int64_first_point_exact_v1"):
                        folder = parallel / implementation; folder.mkdir()
                        child = deepcopy(child_spec)
                        child["prepared_path"] = str(base / (implementation + "-prepared.npz"))
                        result = executor.submit(prepare_and_render_frame, chunks, child, str(folder), args,
                            "same-input", {**parameters, "voxel_implementation": implementation},
                            time.monotonic()).result(timeout=30)
                        results.append((result, folder, child))
            finally:
                for key, value in before.items():
                    if value is None: os.environ.pop(key, None)
                    else: os.environ[key] = value
            expected.pop("timing")
            for actual, folder, child in results:
                timing = actual.pop("timing")
                self.assertEqual(expected, actual)
                self.assertGreater(timing["prepare_and_render_seconds"], 0)
                self.assertGreaterEqual(timing["ready_elapsed_seconds"], 0)
                for view in ("over_shoulder", "global_top"):
                    self.assertEqual(sha256(serial / expected[view]), sha256(folder / actual[view]))
                with np.load(serial / expected["depth"]) as left, np.load(folder / actual["depth"]) as right:
                    self.assertEqual(left.files, right.files)
                    for key in left.files: np.testing.assert_array_equal(left[key], right[key])
                with np.load(expected_spec["prepared_path"]) as left, np.load(child["prepared_path"]) as right:
                    np.testing.assert_array_equal(left["points"], right["points"])


if __name__ == "__main__":
    unittest.main()

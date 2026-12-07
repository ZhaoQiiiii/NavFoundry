import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import json
import hashlib
import threading
from functools import partial
from http.server import ThreadingHTTPServer
from urllib.request import urlopen
from urllib.error import HTTPError
import numpy as np

from video2data.wyl_pipeline import vendor_imports, render_arguments, check_connection, timestamp_ns, order_odometry
from video2data.wyl_review_server import ns_as_strings, review_data, Handler


class WylTests(unittest.TestCase):
    def test_timestamp_precision(self):
        value = 1769159349393095493
        out = ns_as_strings({"header_ns": value, "contributing_clouds": [{"record_ns": value}], "frame_index": 1})
        self.assertEqual(out["header_ns"], str(value))
        self.assertEqual(out["contributing_clouds"][0]["record_ns"], str(value))
        self.assertEqual(out["frame_index"], 1)

    def test_wire_mismatch_rejected(self):
        class Store:
            def generate_msgdef(self, *args, **kwargs): return ("", "correct")
        conn = SimpleNamespace(msgtype="nav_msgs/msg/Odometry", digest="wrong", topic="/odom")
        with self.assertRaisesRegex(ValueError, "wire_digest"):
            check_connection(conn, Store(), "nav_msgs/msg/Odometry")

    def test_ns_conversion(self):
        self.assertEqual(timestamp_ns(SimpleNamespace(stamp=SimpleNamespace(sec=100, nanosec=7))), 100000000007)

    def test_multiple_input_lineage_preserves_both_sources(self):
        from video2data.common.lineage.client import make_event
        state = {"run_id": "11111111-1111-4111-8111-111111111111", "namespace": "test",
                 "job_name": "paired", "input_dataset": "cloud", "input_datasets": ["cloud", "odom"],
                 "code_sha256": hashlib.sha256(b"wyl_two_source_protocol_fixture").hexdigest(), "parameters": {}, "stage": "render",
                 "schema_base_url": "http://127.0.0.1:8098/schemas", "batch_id": "two_bags",
                 "processing_status": "running"}
        event = make_event(state, "START")
        self.assertEqual([x["name"] for x in event["inputs"]], ["cloud", "odom"])

    def test_small_odom_reordering_is_explicit(self):
        ordered, info = order_odometry([{"message_index": 0, "header_ns": 100}, {"message_index": 1, "header_ns": 96}])
        self.assertEqual([r["message_index"] for r in ordered], [1, 0])
        self.assertEqual(info["maximum_reversal_ns"], 4)
        self.assertEqual(info["small_header_reversal_count"], 1)

    def test_clock_reset_not_silently_sorted(self):
        with self.assertRaisesRegex(ValueError, "clock_reset"):
            order_odometry([{"message_index": 0, "header_ns": 100000001}, {"message_index": 1, "header_ns": 0}])

    def test_live_waiting_then_committed_pair_and_file_allowlist(self):
        run_id = "11111111-1111-4111-8111-111111111111"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "runs" / run_id
            output = work / "publishing"
            (output / "over_shoulder").mkdir(parents=True)
            (work / "state.json").write_text(json.dumps({"run_id": run_id, "batch_id": "test",
                "code_sha256": "example", "parameters": {}, "publication_status": "pending"}))
            self.assertEqual(review_data(root, run_id)["rows"], [])
            row = {"over_shoulder": "over_shoulder/frame_0000.png", "global_top": "global_top/frame_0000.png",
                   "depth": "depth/frame_0000.npz"}
            (work / "live_index.json").write_text(json.dumps({"rows": [row]}))
            (output / row["over_shoulder"]).write_bytes(b"committed-frame")
            (output / "over_shoulder/frame_0001.png").write_bytes(b"not-committed")
            self.assertEqual(review_data(root, run_id)["base_url"], "/live/" + run_id + "/")
            server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, root=root))
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                base = "http://127.0.0.1:" + str(server.server_port)
                with urlopen(base + "/live/" + run_id + "/" + row["over_shoulder"]) as response:
                    self.assertEqual(response.read(), b"committed-frame")
                for path in ("over_shoulder/frame_0001.png", "../../state.json"):
                    with self.assertRaises(HTTPError) as error:
                        urlopen(base + "/live/" + run_id + "/" + path)
                    self.assertEqual(error.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()
                worker.join()

    def test_compact_live_index_reads_only_requested_contiguous_tail(self):
        run_id = "22222222-2222-4222-8222-222222222222"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "runs" / run_id
            (work / "publishing").mkdir(parents=True)
            (work / "live_rows").mkdir()
            (work / "state.json").write_text(json.dumps({"code_sha256": "example", "parameters": {}}))
            (work / "live_index.json").write_text(json.dumps({"frame_count": 2}))
            for i in range(2):
                (work / "live_rows" / f"frame_{i:04d}.json").write_text(json.dumps({"frame_index": i}))
            data = review_data(root, run_id, after=1)
            self.assertEqual(data["rows_offset"], 1)
            self.assertEqual(data["total_frames"], 2)
            self.assertEqual(data["rows"], [{"frame_index": 1}])
            self.assertEqual(review_data(root, run_id, after=2)["rows"], [])

    def test_real_renderer_depth(self):
        v = vendor_imports()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = render_arguments(output)
            pose = {"position": np.array([0, 0, 0], dtype=np.float32), "rotation": np.eye(3),
                    "body_forward_axis": "x", "world_up_axis": "z"}
            rng = np.random.default_rng(6)
            points = np.column_stack([rng.uniform(1, 10, 2000), rng.uniform(-3, 3, 2000),
                                      rng.uniform(-2, 2, 2000), rng.uniform(0, 150, 2000)]).astype(np.float32)
            stats = v["render_rviz_sim"](points, output/"rear.png", pose, args, depth_output_path=output/"depth.npz")
            v["render_global_topdown"](points, output/"top.png", [{"position": [0, 0, 0]}], pose, args)
            self.assertGreater(stats["visible_points"], 0)
            with np.load(output/"depth.npz") as depth:
                self.assertGreater(len(depth["ray_distance"]), 0)
                self.assertTrue((depth["ray_distance"] > 0).all())
            self.assertTrue((output/"rear.png").is_file())
            self.assertTrue((output/"top.png").is_file())


if __name__ == "__main__":
    unittest.main()

"""Offline adapter for Wan Yuanliang's real FAST-LIO paired-view renderer.

No rospy, old statistical projection, or guessed custom-message decoding is used.
The unchanged vendor modules are deployed under wyl_vendor/fastlio_bev.
"""
import argparse
from collections import deque
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile
from contextlib import ExitStack

import numpy as np

from video2data.common.storage.local import atomic_bytes, atomic_json, canonical, digest, inventory, read_json, sha256, check_files
from video2data.common.lineage.client import Outbox, make_event, query_run, query_graph
from video2data.config import Config
from video2data.tasks.acquisition import acquire


OPERATOR = "wyl_fastlio_paired_views"
OPERATOR_VERSION = "offline-adapter-1.4.0"
VENDOR = Path(__file__).parent / "wyl_vendor"


def vendor_imports():
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    from fastlio_bev.cli import build_arg_parser, validate_args
    from fastlio_bev.rendering import render_rviz_sim
    from fastlio_bev.global_top import render_global_topdown
    from fastlio_bev.camera import resolve_rear45_camera_collision, rear45_camera, rear45_intrinsics
    from fastlio_bev.pointcloud import pointcloud2_to_points
    from fastlio_bev.geometry import quaternion_to_rotation
    from fastlio_bev.sampling import sample_chunks, voxel_downsample
    return locals()


def render_arguments(output):
    v = vendor_imports()
    args = v["build_arg_parser"]().parse_args(["--output_dir", str(output)])
    changes = dict(image_width=960, image_height=540, rear45_color_mode="height",
                   rear45_color_map="cyan_yellow_orange_red", rear45_alpha=0.4,
                   rear45_brightness_adjust=-0.2, rear45_contrast_adjust=0.25,
                   max_render_points=120000, render_voxel_size=0.08,
                   max_accumulated_frames=40, rear45_max_camera_distance=45.0)
    for key, value in changes.items():
        setattr(args, key, value)
    return v["validate_args"](args)


def timestamp_ns(header):
    return int(header.stamp.sec) * 1000000000 + int(header.stamp.nanosec)


def check_connection(connection, typestore, expected_type):
    if connection.msgtype != expected_type:
        raise ValueError("selected_topic_type_mismatch")
    expected = typestore.generate_msgdef(expected_type, ros_version=1)[1]
    if connection.digest != expected:
        raise ValueError("selected_topic_wire_digest_mismatch:" + connection.topic)
    return {"topic": connection.topic, "type": expected_type, "declared_digest": connection.digest,
            "expected_digest": expected, "validated": True, "message_count": connection.msgcount}


def order_odometry(rows, tolerance_ns=100000000):
    reversals = [rows[i-1]["header_ns"]-rows[i]["header_ns"] for i in range(1, len(rows))
                 if rows[i]["header_ns"] < rows[i-1]["header_ns"]]
    if max(reversals, default=0) > tolerance_ns:
        raise ValueError("odom_clock_reset_or_large_reordering")
    ordered = sorted(rows, key=lambda r: (r["header_ns"], r["message_index"]))
    return ordered, {"small_header_reversal_count": len(reversals), "maximum_reversal_ns": max(reversals, default=0),
                     "action": "stable_sort_by_header_preserving_source_message_index", "tolerance_ns": tolerance_ns}


def code_snapshot(target):
    base = Path(__file__).resolve().parent.parent
    sources = [Path(__file__).resolve(), Path(__file__).with_name("wyl_review_server.py"),
               Path(__file__).with_name("voxel_exact.py")]
    sources += sorted((VENDOR / "fastlio_bev").glob("*.py"))
    sources += sorted((base / "video2data" / "common" / "lineage").glob("*.py"))
    sources += sorted((base / "video2data" / "common" / "storage").glob("*.py"))
    sources += [base / "video2data" / "config.py", base / "video2data" / "tasks" / "acquisition.py",
                base / "video2data" / "tasks" / "ros_reader.py", base / "video2data" / "tasks" / "base.py"]
    sources += sorted((base / "video2data" / "core").rglob("*.py"))
    rows = [{"path": p.relative_to(base).as_posix(), "sha256": sha256(p), "size": p.stat().st_size}
            for p in sources if p.is_file()]
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        for row in rows:
            archive.writestr(row["path"], (base / row["path"]).read_bytes())
    atomic_json(target / "code_manifest.json", rows)
    atomic_bytes(target / "code_bundle.zip", data.getvalue())
    return digest(rows), digest([r for r in rows if "/wyl_vendor/" in r["path"]])


def prepare_point_arrays(chunks, path, parameters):
    """One deterministic preparation implementation shared by both executors."""
    v = vendor_imports()
    all_points = np.concatenate(chunks, axis=0)
    implementation = parameters.get("voxel_implementation", "vendor_axis_unique")
    if implementation == "packed_int64_first_point_exact_v1":
        from video2data.voxel_exact import voxel_downsample
        points = voxel_downsample(all_points, parameters["voxel_size"])
    elif implementation == "vendor_axis_unique":
        points = v["voxel_downsample"](all_points, parameters["voxel_size"])
    else:
        raise ValueError("unknown_voxel_implementation")
    points = v["sample_chunks"]([points], 1, parameters["max_render_points"])
    if isinstance(points, (list, tuple)):
        points = np.concatenate(points, axis=0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, points=points)
    return {"input_points_before_voxel": len(all_points), "render_points": len(points)}


def prepare_frames(bag_path, source, work, parameters, on_frame=None, on_raw_frame=None):
    """Decode only standard PointCloud2/Odometry; causal history and past-only odom."""
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore
    if on_frame is not None and on_raw_frame is not None:
        raise ValueError("prepared_and_raw_callbacks_are_mutually_exclusive")
    v = vendor_imports()
    store = get_typestore(Stores.ROS1_NOETIC)
    cloud_topic, odom_topic = parameters["cloud_topic"], parameters["odom_topic"]
    odometry = []
    with ExitStack() as stack:
        reader = stack.enter_context(Reader(Path(bag_path)))
        odom_reader = (stack.enter_context(Reader(Path(source["odom_bag_path"])))
                       if source.get("odom_bag_path") else reader)
        cloud_connections = [c for c in reader.connections if c.topic == cloud_topic]
        odom_connections = [c for c in odom_reader.connections if c.topic == odom_topic]
        if not cloud_connections or not odom_connections:
            raise ValueError("selected_cloud_or_odom_topic_missing")
        contracts = [check_connection(c, store, "sensor_msgs/msg/PointCloud2") for c in cloud_connections]
        contracts += [check_connection(c, store, "nav_msgs/msg/Odometry") for c in odom_connections]
        selected = set(range(parameters["start_cloud_index"],
                             parameters["start_cloud_index"] + parameters["max_frames"]*parameters["stride"],
                             parameters["stride"]))
        first_record, last_record = None, None
        for index, (_, record_ns, _) in enumerate(reader.messages(connections=cloud_connections)):
            if index == min(selected):
                first_record = record_ns
            if index == max(selected):
                last_record = record_ns
                break
        if first_record is None or last_record is None:
            raise ValueError("insufficient_selected_frames")
        # Validate poses actually eligible for this output interval. An unrelated
        # reset outside it must not be silently sorted into its trajectory.
        odom_start = first_record - 100000000
        for index, (connection, record_ns, raw) in enumerate(odom_reader.messages(connections=odom_connections)):
            if record_ns < odom_start:
                continue
            if record_ns > last_record:
                break
            message = store.deserialize_ros1(raw, connection.msgtype)
            header_ns = timestamp_ns(message.header)
            p, q = message.pose.pose.position, message.pose.pose.orientation
            if not np.isfinite([p.x, p.y, p.z, q.x, q.y, q.z, q.w]).all():
                raise ValueError("odom_nonfinite")
            if sum(x*x for x in (q.x, q.y, q.z, q.w)) < 1e-8:
                raise ValueError("odom_invalid_quaternion")
            odometry.append({"position": [p.x, p.y, p.z], "quaternion_xyzw": [q.x, q.y, q.z, q.w],
                             "header_ns": header_ns, "record_ns": record_ns, "message_index": index,
                             "frame_id": message.header.frame_id, "child_frame_id": message.child_frame_id})
        odometry, ordering_info = order_odometry(odometry)
        ordering_info.update(scope="selected_output_record_window_plus_100ms_past",
                             record_start_ns=odom_start, record_end_ns=last_record,
                             outside_window="not_used_or_certified_by_this_pose_check")
        atomic_json(work / "odom_ordering_quality.json", ordering_info)
        odom_times = np.array([o["header_ns"] for o in odometry], dtype=np.int64)
        history = deque(maxlen=parameters["history_frames"])
        trajectory = []
        specs, previous = [], -1
        for index, (connection, record_ns, raw) in enumerate(reader.messages(connections=cloud_connections)):
            if index > max(selected):
                break
            message = store.deserialize_ros1(raw, connection.msgtype)
            header_ns = timestamp_ns(message.header)
            if header_ns < previous:
                raise ValueError("cloud_header_time_reversal")
            previous = header_ns
            if message.header.frame_id != "world":
                raise ValueError("registered_cloud_world_frame_required")
            if int(message.row_step) != int(message.width)*int(message.point_step):
                raise ValueError("padded_cloud_layout_not_supported_by_vendor")
            if len(message.data) != int(message.height)*int(message.row_step):
                raise ValueError("pointcloud_buffer_size_mismatch")
            points = v["pointcloud2_to_points"](message, 1)
            if not len(points):
                raise ValueError("pointcloud_empty")
            cloud_row = {"topic": cloud_topic, "source_message_index": index, "record_ns": record_ns,
                         "header_ns": header_ns, "frame_id": message.header.frame_id, "point_count": len(points)}
            history.append((cloud_row, points))
            if index not in selected:
                continue
            oi = int(np.searchsorted(odom_times, header_ns, side="right"))-1
            # A header may precede the cloud while its actual message arrives later.
            # Require both clocks to be past-only; preserve the chosen source index.
            while oi >= 0 and odometry[oi]["record_ns"] > record_ns:
                oi -= 1
            if oi < 0:
                raise ValueError("no_past_odom")
            odom = odometry[oi]
            delta = header_ns - odom["header_ns"]
            if delta > 100000000:
                raise ValueError("odom_alignment_gap_exceeds_100ms")
            if odom["frame_id"] != message.header.frame_id:
                raise ValueError("cloud_odom_frame_mismatch")
            pose = {"position": odom["position"], "quaternion_xyzw": odom["quaternion_xyzw"],
                    "body_forward_axis": "x", "world_up_axis": "z"}
            trajectory.append({"position": odom["position"], "header_ns": odom["header_ns"]})
            frame = len(specs)
            path = work / "prepared" / f"frame_{frame:04d}.npz"
            point_chunks = tuple(p for _, p in history)
            spec = {"frame_index": frame, "source_asset_id": source["bag_asset"]["asset_id"],
                    "episode_id": source["episode_id"], **cloud_row,
                    "contributing_clouds": [row for row, _ in history],
                    "odom_source": {"source_asset_id": source.get("odom_asset", source["bag_asset"])["asset_id"], "topic": odom_topic, **odom},
                    "alignment": {"method": "previous_odom_by_header", "delta_ns": delta,
                                  "maximum_allowed_ns": 100000000, "uses_future_odom": False,
                                  "record_time_gate": "odom_record_ns_not_after_cloud_record_ns",
                                  "odom_ordering_quality": ordering_info},
                    "pose": pose, "trajectory": list(trajectory), "prepared_path": str(path),
                    "causal_window": {"cloud_min_ns": history[0][0]["header_ns"], "cloud_max_ns": header_ns,
                                      "uses_future_cloud": False}}
            if on_raw_frame is not None:
                # Workers receive the exact immutable past window and trajectory.
                # Do not retain N copies of growing trajectories in main memory
                # or in the prepared index once they have been submitted.
                on_raw_frame(point_chunks, spec)
                specs.append({key: value for key, value in spec.items() if key != "trajectory"})
                print(json.dumps({"submitted_frame": frame, "cloud_index": index,
                                  "history_clouds": len(point_chunks)}), flush=True)
            else:
                spec.update(prepare_point_arrays(point_chunks, path, parameters))
                specs.append(spec)
                print(json.dumps({"prepared_frame": frame, "cloud_index": index,
                                  "render_points": spec["render_points"]}), flush=True)
                if on_frame is not None:
                    on_frame(spec)
    if len(specs) != parameters["max_frames"]:
        raise ValueError("insufficient_selected_frames")
    atomic_json(work / "topic_contracts.json", contracts)
    atomic_json(work / "prepared_index.json", specs)
    return specs, contracts


def render_chunk(specs, output, args_dict, identity):
    v = vendor_imports()
    output = Path(output)
    args = argparse.Namespace(**args_dict)
    block = output / "checkpoints" / (f"chunk_{specs[0]['frame_index']:04d}")
    checkpoint = block / "complete.json"
    if checkpoint.exists():
        result = read_json(checkpoint)
        if result["identity"] != identity:
            raise ValueError("checkpoint_identity_mismatch")
        check_files(output, result["files"])
        return result["rows"]
    block.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in specs:
        frame_started = time.monotonic()
        number = spec["frame_index"]
        name = f"frame_{number:04d}"
        points = np.load(spec["prepared_path"], allow_pickle=False)["points"]
        pose = dict(spec["pose"])
        pose["position"] = np.array(pose["position"], dtype=np.float32)
        pose["rotation"] = v["quaternion_to_rotation"](*pose["quaternion_xyzw"])
        camera_args, collision = v["resolve_rear45_camera_collision"]([points], pose, args)
        rear = output / "over_shoulder" / (name + ".png")
        top = output / "global_top" / (name + ".png")
        depth = output / "depth" / (name + ".npz")
        for path in (rear, top, depth):
            path.parent.mkdir(parents=True, exist_ok=True)
        stats = v["render_rviz_sim"](points, rear, pose, camera_args, depth_output_path=depth)
        bounds, count = v["render_global_topdown"](points, top, spec["trajectory"], pose, args)
        camera = v["rear45_camera"](pose, camera_args)
        row = {k: value for k, value in spec.items() if k not in {"prepared_path", "trajectory"}}
        row.update({"over_shoulder": rear.relative_to(output).as_posix(), "global_top": top.relative_to(output).as_posix(),
                    "depth": depth.relative_to(output).as_posix(), "collision": collision,
                    "global_bounds": bounds, "camera_position": camera[0].tolist(),
                    "camera_axes_forward_right_up": [a.tolist() for a in camera[1:]],
                    "camera_intrinsics_f_cx_cy": v["rear45_intrinsics"](camera_args),
                    "statistics": {k: val for k, val in stats.items() if k != "over_shoulder_depth"}})
        row["timing"] = {"render_seconds": time.monotonic()-frame_started}
        rows.append(row)
        print(json.dumps({"rendered_frame": number, "visible_points": stats["visible_points"]}), flush=True)
    files = [{"path": row[key], "size": (output / row[key]).stat().st_size, "sha256": sha256(output / row[key])}
             for row in rows for key in ("over_shoulder", "global_top", "depth")]
    atomic_json(checkpoint, {"identity": identity, "files": files, "rows": rows})
    return rows


def dense_worker_init():
    # The parent sets these before spawn so NumPy sees them on import; retain
    # them here as an explicit per-worker invariant as well.
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"


def prepare_and_render_frame(chunks, spec, output, args_dict, identity, parameters, started):
    """CPU worker: identical preparation and unchanged real WYL renderer."""
    worker_started = time.monotonic()
    prepared = dict(spec)
    prepared.update(prepare_point_arrays(chunks, prepared["prepared_path"], parameters))
    prepare_seconds = time.monotonic() - worker_started
    row = render_chunk([prepared], output, args_dict, identity)[0]
    row["timing"].update(prepare_seconds=prepare_seconds,
                         prepare_and_render_seconds=time.monotonic() - worker_started,
                         ready_elapsed_seconds=time.monotonic() - started)
    return row


class OrderedDenseDispatcher:
    """Bound queued work plus out-of-order results; commit only a full prefix."""
    def __init__(self, executor, commit, max_pending=4):
        if not 1 <= max_pending <= 4:
            raise ValueError("dense_pending_limit_must_be_1_to_4")
        self.executor, self.commit = executor, commit
        self.max_pending = max_pending
        self.pending, self.buffer = {}, {}
        self.next_index = 0
        self.submitted = 0
        self.maximum_outstanding = 0

    def collect(self, block=False):
        from concurrent.futures import FIRST_COMPLETED, wait
        if not self.pending:
            return
        done, _ = wait(self.pending, timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for future in done:
            expected = self.pending.pop(future)
            row = future.result()  # Propagate failure, never silently skip a frame.
            if row["frame_index"] != expected or expected in self.buffer or expected < self.next_index:
                raise ValueError("dense_result_frame_identity_mismatch")
            self.buffer[expected] = row
        while self.next_index in self.buffer:
            row = self.buffer.pop(self.next_index)
            self.commit(row)
            self.next_index += 1

    def submit(self, frame_index, function, *args):
        if frame_index != self.submitted:
            raise ValueError("dense_submit_indices_not_contiguous")
        self.collect()
        while len(self.pending) + len(self.buffer) >= self.max_pending:
            self.collect(block=True)
        future = self.executor.submit(function, *args)
        self.pending[future] = frame_index
        self.submitted += 1
        self.maximum_outstanding = max(self.maximum_outstanding, len(self.pending) + len(self.buffer))

    def finish(self):
        while self.pending:
            self.collect(block=True)
        if self.buffer or self.next_index != self.submitted:
            raise ValueError("dense_output_prefix_incomplete")


def prepare_dense_frames(bag_path, source, work, parameters, output, args_dict, identity, started, commit):
    """Spawn at most two single-thread CPU workers; preserve serial mode intact."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    workers = parameters["dense_workers"]
    if workers not in (1, 2):
        raise ValueError("dense_workers_must_be_1_or_2")
    keys = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    prior = {key: os.environ.get(key) for key in keys}
    try:
        dense_worker_init()
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=dense_worker_init) as executor:
            counts = {}
            def completed(row):
                counts[row["frame_index"]] = {key: row[key] for key in ("render_points", "input_points_before_voxel")}
                commit(row)
            dispatcher = OrderedDenseDispatcher(executor, completed, max_pending=4)
            def submit(chunks, spec):
                dispatcher.submit(spec["frame_index"], prepare_and_render_frame,
                                  chunks, spec, str(output), args_dict, identity, parameters, started)
            specs, contracts = prepare_frames(bag_path, source, work, parameters, on_raw_frame=submit)
            dispatcher.finish()
            for spec in specs:
                spec.update(counts[spec["frame_index"]])
            atomic_json(Path(work) / "prepared_index.json", specs)
            atomic_json(Path(work) / "dense_executor.json", {"workers": workers, "worker_cpu_threads": 1,
                "submitted": dispatcher.submitted, "committed": dispatcher.next_index,
                "maximum_outstanding": dispatcher.maximum_outstanding, "pending_limit": 4,
                "completion_policy": "contiguous_frame_index_prefix", "gpu_used": False})
            return specs, contracts
    finally:
        for key, value in prior.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def verify(root, run_id, endpoint):
    """Independent persisted-file and exact Marquez Run checks."""
    published = Path(root) / "published" / run_id
    manifest = read_json(published / "dataset_manifest.json")
    check_files(published, manifest["files"])
    rows = [json.loads(l) for l in (published / "frame_mapping.jsonl").read_text().splitlines()]
    if len(rows) != manifest["frame_count"]:
        raise ValueError("frame_count_mismatch")
    from PIL import Image
    for i, row in enumerate(rows):
        if row["frame_index"] != i or any(c["header_ns"] > row["header_ns"] for c in row["contributing_clouds"]):
            raise ValueError("frame_order_or_causality_failed")
        if row["odom_source"]["header_ns"] > row["header_ns"]:
            raise ValueError("future_odom_used")
        for key in ("over_shoulder", "global_top"):
            with Image.open(published / row[key]) as im:
                if im.size != (960, 540):
                    raise ValueError("image_dimensions_invalid")
                im.verify()
        with np.load(published / row["depth"], allow_pickle=False) as dep:
            if not len(dep["ray_distance"]) or not np.isfinite(dep["ray_distance"]).all() or (dep["ray_distance"] <= 0).any():
                raise ValueError("depth_numeric_invalid")
    run = query_run(endpoint, run_id)
    if run.get("state") != "COMPLETED":
        raise ValueError("marquez_run_not_completed")
    inputs, outputs = run.get("inputDatasetVersions", []), run.get("outputDatasetVersions", [])
    expected_inputs = manifest.get("input_datasets", [manifest["input_dataset"]])
    if len(inputs) != len(expected_inputs) or len(outputs) != 1:
        raise ValueError("marquez_run_input_output_count_invalid")
    if ({i["datasetVersionId"]["name"] for i in inputs} != set(expected_inputs) or
            outputs[0]["datasetVersionId"]["name"] != manifest["output_dataset"]):
        raise ValueError("marquez_run_input_output_identity_invalid")
    graph = query_graph(endpoint, manifest["namespace"], manifest["job_name"])
    expected = set(expected_inputs) | {manifest["output_dataset"], manifest["job_name"]}
    found = {node.get("data", {}).get("name") for node in graph.get("graph", [])}
    if not expected.issubset(found):
        raise ValueError("marquez_graph_missing_nodes")
    code = read_json(published / "code_manifest.json")
    with zipfile.ZipFile(published / "code_bundle.zip") as bundle:
        import hashlib
        for record in code:
            if hashlib.sha256(bundle.read(record["path"])).hexdigest() != record["sha256"]:
                raise ValueError("code_bundle_mismatch")
    report = {"run_id": run_id, "status": "passed", "frames": len(rows), "file_hashes": "passed",
              "images": "passed", "depth_npz": "passed", "causality": "past_only",
              "marquez_state": run["state"], "exact_run_inputs": len(inputs),
              "exact_run_outputs": len(outputs), "graph": "passed", "code_bundle": "passed",
              "training_eligible": False, "actual_operator": OPERATOR,
              "limitations": ["coordinates_units_and_extrinsics_unverified", "ray_distance_is_virtual_camera_range_not_z_depth",
                              "registered_clouds_may_include_upstream_noncausal_processing_not_audited", "no_rgb_sync_or_action_labels"]}
    atomic_json(Path(root) / "runs" / run_id / "reports" / "verification.json", report)
    return report


def run(root, source_path, endpoint, serial=False, live=False, max_frames=16,
        start_cloud_index=100, stride=10, batch_id=None, odom_source_path=None,
        cloud_topic="/cloud_registered_no_point_filter", odom_topic="/ekf_quat/ekf_odom", dense_workers=0,
        exact_fast_voxel=False):
    started = time.monotonic()
    timing = {}
    if not 1 <= max_frames <= 10000 or start_cloud_index < 0 or not 1 <= stride <= 1000:
        raise ValueError("invalid_frame_selection")
    if dense_workers not in (0, 1, 2):
        raise ValueError("dense_workers_must_be_0_1_or_2")
    live = bool(live or dense_workers)
    # Derive lineage identity from the actual input, not the old demo ZIP.
    from video2data.tasks.acquisition import file_record
    source_hash = file_record(source_path)["sha256"]
    input_datasets = ["source_" + source_hash]
    if odom_source_path:
        odom_hash = file_record(odom_source_path)["sha256"]
        if odom_hash != source_hash:
            input_datasets.append("source_" + odom_hash)
    timing["input_hash_seconds"] = time.monotonic()-started
    root = Path(root)
    run_id = str(uuid.uuid4())
    work = root / "runs" / run_id
    output = work / "publishing"
    output.mkdir(parents=True, exist_ok=False)
    parameters = {"cloud_topic": cloud_topic, "odom_topic": odom_topic,
                  "max_frames": max_frames, "start_cloud_index": start_cloud_index, "stride": stride, "history_frames": 40,
                  "voxel_size": 0.08, "max_render_points": 120000,
                  "voxel_implementation": "packed_int64_first_point_exact_v1" if exact_fast_voxel else "vendor_axis_unique",
                  "chunk_size": 1 if live else 8, "concurrency": dense_workers or (1 if live else 2),
                  "dense_workers": dense_workers, "dense_max_pending": 4 if dense_workers else 0,
                  "preview_fps": 10, "executor": "incremental_process_pool" if dense_workers else
                  "incremental_serial" if live else "serial" if serial else "ray"}
    args = render_arguments(output)
    args.topic = parameters["cloud_topic"]
    args.odom_topic = parameters["odom_topic"]
    parameters["renderer_arguments"] = {k: val for k, val in vars(args).items() if k != "output_dir"}
    code_hash, vendor_hash = code_snapshot(output)
    state = {"run_id": run_id, "namespace": "wfzf_wyl_20261016", "job_name": "mine_rosbag_to_wyl_views",
             "input_dataset": "source_" + source_hash,
             "input_datasets": input_datasets,
             "batch_id": batch_id or (Path(source_path).stem + "_" + str(max_frames) + "frame"),
             "code_sha256": code_hash, "parameters": parameters, "live": live,
             "completed_frames": 0, "requested_frames": max_frames,
             "schema_base_url": "http://127.0.0.1:8098/schemas", "stage": "acquisition", "processing_status": "running",
             "publication_status": "pending", "lineage_status": "pending", "manifest_uri": None}
    outbox = Outbox(work / "outbox", endpoint)
    def save():
        atomic_json(work / "state.json", state)
    save()
    print(json.dumps({"run_id": run_id, "live": live, "requested_frames": max_frames}), flush=True)
    outbox.enqueue(make_event(state, "START")); outbox.drain()
    try:
        acquisition_started = time.monotonic()
        config = Config(root=root, source=Path(source_path), acquisition_complete=True,
                        expected_sha256=source_hash)
        source = acquire(config)
        if odom_source_path:
            odom = acquire(Config(root=root, source=Path(odom_source_path), acquisition_complete=True,
                                  expected_sha256=odom_hash))
            source["odom_bag_path"] = odom["bag_path"]
            source["odom_asset"] = odom["bag_asset"]
            unique = {a["asset_id"]: a for a in source["asset_manifest"]["assets"] + odom["asset_manifest"]["assets"]}
            source["asset_manifest"]["assets"] = list(unique.values())
            source["episode_id"] = "episode_" + digest({"assets": sorted(unique), "association": "explicit_cloud_odom_pair"})
            episode = source["episode_manifest"]
            episode.update(episode_id=source["episode_id"], asset_ids=list(unique),
                           association="explicit_cloud_odom_pair_header_and_record_gated",
                           odom_bag_asset_id=odom["bag_asset"]["asset_id"],
                           source_time_ranges_ns=[episode["time_range_ns"], odom["episode_manifest"]["time_range_ns"]],
                           modalities=episode["modalities"] + odom["episode_manifest"]["modalities"])
        timing["acquisition_seconds"] = time.monotonic()-acquisition_started
        atomic_json(output / "asset_manifest.json", source["asset_manifest"])
        atomic_json(output / "episode_manifest.json", source["episode_manifest"])
        identity = digest({"inputs": input_datasets, "parameters": parameters, "code": code_hash})
        state["stage"] = "preparing_odometry"; save()
        live_rows = []
        def on_frame(spec):
            frame_started = time.monotonic()
            new_rows = render_chunk([spec], output, vars(args), identity)
            for row in new_rows:
                row["timing"]["ready_elapsed_seconds"] = time.monotonic()-started
            live_rows.extend(new_rows)
            # The index is the commit point: only fully written image pairs,
            # depth and hashed checkpoints become visible to the read-only UI.
            atomic_json(work / "live_index.json", {"rows": live_rows})
            state.update(stage="wyl_conversion", completed_frames=len(live_rows),
                         last_frame_seconds=time.monotonic()-frame_started,
                         elapsed_seconds=time.monotonic()-started)
            save()
            if len(live_rows) == 1:
                timing["first_pair_ready_seconds"] = time.monotonic()-started
                outbox.enqueue(make_event(state, "RUNNING")); outbox.drain()
        def on_dense_row(row):
            if row["frame_index"] != len(live_rows):
                raise ValueError("dense_live_commit_not_contiguous")
            row["timing"]["committed_elapsed_seconds"] = time.monotonic()-started
            # Persist the pair's immutable row first; one small index is the
            # publication commit point. Never rewrite the whole growing list.
            atomic_json(work / "live_rows" / f"frame_{row['frame_index']:04d}.json", row)
            live_rows.append(row)
            atomic_json(work / "live_index.json", {"frame_count": len(live_rows)})
            state.update(stage="wyl_conversion", completed_frames=len(live_rows),
                         last_frame_seconds=row["timing"]["prepare_and_render_seconds"],
                         elapsed_seconds=time.monotonic()-started)
            save()
            if len(live_rows) == 1:
                timing["first_pair_ready_seconds"] = time.monotonic()-started
                outbox.enqueue(make_event(state, "RUNNING")); outbox.drain()
            print(json.dumps({"committed_frame": row["frame_index"], "completed_frames": len(live_rows),
                              "render_seconds": row["timing"]["render_seconds"],
                              "ready_elapsed_seconds": row["timing"]["ready_elapsed_seconds"]}), flush=True)
        if dense_workers:
            specs, contracts = prepare_dense_frames(source["bag_path"], source, work, parameters,
                output, vars(args), identity, started, on_dense_row)
        else:
            specs, contracts = prepare_frames(source["bag_path"], source, work, parameters,
                                             on_frame=on_frame if live else None)
        state["stage"] = "wyl_conversion"; save()
        chunks = [specs[i:i+parameters["chunk_size"]] for i in range(0, len(specs), parameters["chunk_size"])]
        if live:
            result = [live_rows]
        elif serial:
            result = [render_chunk(c, output, vars(args), identity) for c in chunks]
        else:
            import ray
            ray.init(num_cpus=2, include_dashboard=False, ignore_reinit_error=False,
                     _temp_dir="/tmp/wyl_ray_" + run_id[:8], object_store_memory=100*1024**2,
                     runtime_env={"env_vars": {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}})
            try:
                renderer = ray.remote(num_cpus=1, max_retries=0)(render_chunk)
                result = ray.get([renderer.remote(c, str(output), vars(args), identity) for c in chunks])
            finally:
                ray.shutdown()
        rows = sorted([r for block in result for r in block], key=lambda r: r["frame_index"])
        atomic_bytes(output / "frame_mapping.jsonl", b"".join(canonical(row)+b"\n" for row in rows))
        for name in ("global_top", "over_shoulder"):
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-framerate", "10", "-i",
                            str(output/name/"frame_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(output/(name+".mp4"))], check=True)
        geometry = {"operator": OPERATOR, "operator_version": OPERATOR_VERSION,
                    "vendor_identity": "Wan Yuanliang FAST-LIO paired renderer, exact source modules",
                    "vendor_sha256": vendor_hash, "code_sha256": code_hash, "parameters": parameters,
                    "views": ["over_shoulder", "global_top"], "depth_semantics": "nearest_point_ray_distance_from_virtual_camera",
                    "depth_units": "source_native_unverified", "rgb_video": False, "training_eligible": False,
                    "history": "past_40_cloud_messages_only; global_top_uses_same_local_window; trajectory_selected_past_poses",
                    "alignment": "previous_Odometry_by_header_and_record_timestamp_with_100ms_gate; small_out_of_order_headers_stably_sorted; no_video_sync",
                    "topic_contracts": contracts}
        atomic_json(output / "geometry.json", geometry)
        timing["processing_and_encoding_seconds"] = time.monotonic()-started
        atomic_json(output / "run_report.json", {"run_id": run_id, "batch_id": state["batch_id"],
                                                  "elapsed_seconds": time.monotonic()-started, "frame_count": len(rows),
                                                  "timings": timing})
        manifest = {"schema_version": "1.0", "run_id": run_id, "namespace": state["namespace"],
                    "job_name": state["job_name"], "input_dataset": state["input_dataset"],
                    "input_datasets": input_datasets,
                    "output_dataset": "wyl_review_"+run_id, "episode_id": source["episode_id"],
                    "purpose": "review", "training_eligible": False, "frame_count": len(rows),
                    "code_sha256": code_hash, "vendor_sha256": vendor_hash, "parameters_sha256": digest(parameters),
                    "files": inventory(output)}
        atomic_json(output / "dataset_manifest.json", manifest)
        published = root / "published" / run_id
        published.parent.mkdir(parents=True, exist_ok=True)
        os.rename(output, published)
        state.update(stage="published", processing_status="passed", publication_status="passed",
                     completed_frames=len(rows), elapsed_seconds=time.monotonic()-started,
                     manifest_uri=(published/"dataset_manifest.json").as_uri(),
                     manifest_sha256=sha256(published/"dataset_manifest.json"))
        save(); outbox.enqueue(make_event(state, "COMPLETE", manifest["output_dataset"]))
        audit = outbox.drain()
        state["lineage_status"] = "passed" if not audit["pending"] else "pending"; save()
        verification = verify(root, run_id, endpoint)
        timing["total_through_verification_seconds"] = time.monotonic()-started
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        timing["resource"] = {"cpu_user_seconds": usage.ru_utime, "cpu_system_seconds": usage.ru_stime,
                              "process_peak_rss_kib_linux": usage.ru_maxrss,
                              "gpu_used": False, "executor": parameters["executor"]}
        atomic_json(work / "reports" / "timings.json", timing)
        print(json.dumps({"run_id": run_id, "published": str(published), "outbox": audit, "verification": verification}), flush=True)
        return run_id
    except Exception as exc:
        state["error_code"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        if state["publication_status"] == "passed":
            # COMPLETE is terminal. Independent verification failure must not
            # rewrite a completed execution into a contradictory FAIL event.
            state["verification_status"] = "failed"
            save()
        else:
            state.update(stage="failed", processing_status="failed")
            save()
            outbox.enqueue(make_event(state, "FAIL")); outbox.drain()
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "verify", "replay-lineage"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--source")
    parser.add_argument("--run-id")
    parser.add_argument("--endpoint", default="http://127.0.0.1:15000")
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--live", action="store_true", help="render and expose completed pairs during bag processing")
    parser.add_argument("--dense-workers", type=int, choices=[0, 1, 2], default=0,
                        help="bounded CPU worker preparation and rendering; implies live, max two workers")
    parser.add_argument("--exact-fast-voxel", action="store_true",
                        help="opt-in equivalent int64 voxel grouping with overflow fallback; new run/version")
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--start-cloud-index", type=int, default=100)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--batch-id")
    parser.add_argument("--odom-source")
    parser.add_argument("--cloud-topic", default="/cloud_registered_no_point_filter")
    parser.add_argument("--odom-topic", default="/ekf_quat/ekf_odom")
    args = parser.parse_args()
    if args.command == "run":
        run(args.root, args.source, args.endpoint, args.serial, args.live, args.max_frames,
            args.start_cloud_index, args.stride, args.batch_id, args.odom_source,
            args.cloud_topic, args.odom_topic, args.dense_workers, args.exact_fast_voxel)
    elif args.command == "verify":
        print(json.dumps(verify(args.root, args.run_id, args.endpoint)))
    else:
        print(json.dumps(Outbox(Path(args.root)/"runs"/args.run_id/"outbox", args.endpoint).drain()))


if __name__ == "__main__":
    main()

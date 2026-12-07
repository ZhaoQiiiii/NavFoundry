"""Publish existing WYL image pairs on their real ROS header time axis.

This is a new derived dataset/run, never a rewrite of the renderer's publication.
No motion interpolation, new point-cloud rendering, or fixed-rate fast playback.
"""
import argparse
from copy import deepcopy
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid
import zipfile

from video2data.common.lineage.client import Outbox, make_event, query_run, query_graph, query_dataset_version
from video2data.common.storage.local import (atomic_bytes, atomic_json, canonical, check_files, digest,
                                  fsync_dir, inventory, local_path, locked, read_json, safe_child, sha256)

JOB_NAME = "wyl_source_timeline_export"
OPERATOR_VERSION = "source-timeline-1.1.0"
NS_PER_SECOND = 1_000_000_000


def vfr_arguments(help_text=None):
    """Use modern per-stream FPS mode, or the equivalent FFmpeg 4.x vsync."""
    if help_text is None:
        result = subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"],
                                check=True, capture_output=True, text=True)
        help_text = result.stdout + "\n" + result.stderr
    if re.search(r"(?m)^\s*-fps_mode\b", help_text):
        return ["-fps_mode", "vfr"]
    if re.search(r"(?m)^\s*-vsync\b", help_text):
        return ["-vsync", "vfr"]
    raise ValueError("ffmpeg_vfr_mode_not_supported")


def source_timeline(rows, source_end_ns=None):
    """Integer subtraction precedes float conversion, preserving nanosecond origins."""
    if len(rows) < 2:
        raise ValueError("source_timeline_requires_two_distinct_frames")
    stamps = [int(row["header_ns"]) for row in rows]
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("source_header_timestamps_not_strictly_increasing")
    if [row["frame_index"] for row in rows] != list(range(len(rows))):
        raise ValueError("source_frame_indices_not_contiguous")
    end = stamps[-1] if source_end_ns is None else int(source_end_ns)
    if end < stamps[-1]:
        raise ValueError("source_end_precedes_last_selected_observation")
    # An explicit end is the caller's last observed source-cloud timestamp, not
    # an invented requested duration. Preserve that distinction in metadata.
    result = deepcopy(rows)
    for row, stamp in zip(result, stamps):
        row["playback_seconds"] = (stamp - stamps[0]) / NS_PER_SECOND
        row["playback_duration_seconds"] = ((stamps[row["frame_index"] + 1]
            if row["frame_index"] + 1 < len(stamps) else end) - stamp) / NS_PER_SECOND
        row["timeline_policy"] = "source_header_vfr_zero_order_hold_no_interpolation"
    hold = end - stamps[-1]
    result[-1]["terminal_hold"] = {
        "enabled": bool(hold), "start_ns": stamps[-1], "end_ns": end,
        "duration_seconds": hold / NS_PER_SECOND,
        "meaning": "same_last_selected_image_held_to_explicit_last_observed_source_time" if hold else "none",
    }
    info = {"source_timeline": True, "time_basis": "pointcloud_header_ns", "source_start_ns": stamps[0],
            "last_unique_frame_ns": stamps[-1], "source_end_ns": end,
            "end_evidence": "explicit_last_observed_source_header_ns" if source_end_ns is not None else "last_selected_frame_header_ns",
            "end_evidence_verification": "caller_supplied_source_observation_not_rescanned_by_export" if source_end_ns is not None else "verified_parent_mapping_last_selected_header",
            "duration_seconds": (end - stamps[0]) / NS_PER_SECOND,
            "unique_frame_count": len(rows), "terminal_hold_seconds": hold / NS_PER_SECOND,
            "expected_encoded_frame_count": len(rows) + bool(hold), "interpolation": False,
            "terminal_packet": "one_encoder_timebase_tick; not_an_additional_observation",
            "sparse_observation_warning": "holding_images_does_not_create_dense_sensor_frames"}
    return result, info


def _decimal_seconds(ns):
    return format(Decimal(int(ns)) / Decimal(NS_PER_SECOND), ".9f")


def _concat_quote(value):
    if "\n" in value or "\r" in value:
        raise ValueError("newline_in_media_path")
    return "'" + value.replace("'", "'\\''") + "'"


def concat_text(output, rows, view, timeline, ticks=1_000_000):
    """ffconcat durations are the measured unequal gaps, not an artificial FPS."""
    if view not in {"over_shoulder", "global_top"}:
        raise ValueError("unsupported_view")
    lines = ["ffconcat version 1.0"]
    for index, row in enumerate(rows):
        image = safe_child(output, row[view])
        if image.suffix.lower() != ".png" or not image.is_file():
            raise ValueError("source_png_missing")
        lines += ["file " + _concat_quote(str(image)), "option framerate " + str(ticks)]
        if index + 1 < len(rows):
            lines.append("duration " + _decimal_seconds(int(rows[index + 1]["header_ns"]) - int(row["header_ns"])))
        elif timeline["terminal_hold_seconds"]:
            lines.append("duration " + _decimal_seconds(timeline["source_end_ns"] - int(row["header_ns"])))
            # A duplicate endpoint gives ffconcat an explicit terminal PTS.
            # It is not an additional point-cloud observation.
            lines += ["file " + _concat_quote(str(image)), "option framerate " + str(ticks)]
    return "\n".join(lines) + "\n"


def _pts_expression(values, start=0):
    """Balanced table lookup avoids thousands of nested if() expressions."""
    if len(values) == 1:
        return str(values[0])
    middle = len(values) // 2
    return ("if(lt(N," + str(start + middle) + ")," + _pts_expression(values[:middle], start)
            + "," + _pts_expression(values[middle:], start + middle) + ")")


def filter_file_arguments(path):
    result = subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"],
                            check=True, capture_output=True, text=True)
    help_text = result.stdout + "\n" + result.stderr
    # FFmpeg 4.x uses -filter_script; recent builds replace it with the
    # generic slash-prefixed option-file syntax. Neither sends a huge argv.
    name = "-filter_script:v" if re.search(r"(?m)^\s*-filter_script\b", help_text) else "-/filter:v"
    return [name, str(path)]


def input_timing_strategy(mode):
    return "image2_microsecond_setpts_table" if mode[0] == "-vsync" else "ffconcat_per_file_timebase"


def legacy_image_input(output, work, rows, view, timeline, ticks):
    """FFmpeg 4.4 lacks ffconcat per-file options; supply exact PTS explicitly."""
    sequence = work / "image_sequence" / view
    sequence.mkdir(parents=True, exist_ok=True)
    originals = [safe_child(output, row[view]) for row in rows]
    nanoseconds = [int(row["header_ns"]) - int(rows[0]["header_ns"]) for row in rows]
    if timeline["terminal_hold_seconds"]:
        originals.append(originals[-1])
        nanoseconds.append(timeline["source_end_ns"] - int(rows[0]["header_ns"]))
    for index, original in enumerate(originals):
        target = sequence / f"image_{index:06d}.png"
        if target.exists():
            if sha256(target) != sha256(original):
                raise ValueError("legacy_sequence_checkpoint_mismatch")
        else:
            try:
                os.link(original, target)
            except OSError:
                shutil.copy2(original, target)
    pts = [(ns * ticks + NS_PER_SECOND // 2) // NS_PER_SECOND for ns in nanoseconds]
    if any(right <= left for left, right in zip(pts, pts[1:])):
        raise ValueError("source_frames_closer_than_encoder_timebase")
    filter_path = work / (view + ".setpts.filter")
    atomic_bytes(filter_path, ("settb=expr=1/" + str(ticks) + ",setpts='" + _pts_expression(pts) + "'\n").encode())
    return (["-f", "image2", "-framerate", str(ticks), "-i", str(sequence / "image_%06d.png")],
            filter_file_arguments(filter_path))


def probe_video(path):
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_streams",
               "-show_format", "-show_entries", "frame=best_effort_timestamp_time,pkt_duration_time:stream=codec_name,width,height,time_base,duration,nb_frames:format=duration",
               "-of", "json", str(path)]
    data = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    if len(data.get("streams", [])) != 1:
        raise ValueError("video_stream_missing")
    pts = [float(frame["best_effort_timestamp_time"]) for frame in data.get("frames", [])]
    if not pts or any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("encoded_pts_not_strictly_increasing")
    stream = data["streams"][0]
    return {"frames": len(pts), "pts_seconds": pts,
            "duration_seconds": float(stream.get("duration", data["format"]["duration"])),
            "codec": stream["codec_name"], "width": stream["width"], "height": stream["height"],
            "time_base": stream["time_base"]}


def verify_media(path, rows, timeline, ticks=1_000_000):
    media = probe_video(path)
    expected = [row["playback_seconds"] for row in rows]
    if timeline["terminal_hold_seconds"]:
        expected.append(timeline["duration_seconds"])
    tolerance = max(2 / ticks, 0.000002)
    if len(media["pts_seconds"]) != len(expected):
        raise ValueError("encoded_count_differs_from_unique_plus_declared_terminal_hold")
    error = max(abs(a - b) for a, b in zip(media["pts_seconds"], expected))
    if error > tolerance:
        raise ValueError("encoded_pts_not_source_timeline")
    if abs(media["duration_seconds"] - timeline["duration_seconds"]) > tolerance:
        raise ValueError("encoded_duration_not_source_timeline")
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-i", str(path),
                    "-map", "0:v:0", "-f", "null", "-"], check=True, capture_output=True)
    media.update(maximum_pts_error_seconds=error, tolerance_seconds=tolerance, full_decode="passed",
                 unique_observation_frames=len(rows), terminal_endpoint_duplicate=bool(timeline["terminal_hold_seconds"]))
    return media


def encode_view(output, work, rows, view, timeline, identity, codec="libx264"):
    """Checkpoint only new MP4 files; source MP4s are never linked or opened."""
    output, work = Path(output), Path(work)
    ticks = 1000 if codec == "mpeg4" else 1_000_000
    mode = vfr_arguments()
    checkpoint = work / "checkpoints" / (view + ".json")
    path = output / (view + ".mp4")
    if checkpoint.exists():
        saved = read_json(checkpoint)
        if saved["identity"] != identity:
            raise ValueError("timeline_checkpoint_identity_mismatch")
        try:
            check_files(output, saved["files"])
            media = verify_media(path, rows, timeline, ticks)
            media["encoding_vfr_arguments"] = saved["vfr_arguments"]
            return media
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass  # Re-encode this export's damaged view, not the parent's movie.
    strategy = input_timing_strategy(mode)
    if strategy == "image2_microsecond_setpts_table":
        # Legacy concat assumes each PNG has a 1/25 time base. Supplying an
        # explicit image2 time base and balanced PTS lookup avoids that rounding.
        input_args, filter_args = legacy_image_input(output, work, rows, view, timeline, ticks)
    else:
        concat = work / (view + ".ffconcat")
        atomic_bytes(concat, concat_text(output, rows, view, timeline, ticks).encode())
        input_args, filter_args = ["-f", "concat", "-safe", "0", "-i", str(concat)], []
    temporary = output / (".encoding-" + view + ".mp4")
    command = ["ffmpeg", "-v", "error", "-nostdin", "-y", *input_args, *filter_args,
               *mode, "-enc_time_base", "1:" + str(ticks), "-c:v", codec,
               "-threads", "1", "-bf", "0", "-pix_fmt", "yuv420p", "-video_track_timescale", str(ticks)]
    command += ["-preset", "veryfast", "-crf", "20"] if codec == "libx264" else ["-q:v", "2"]
    command += ["-movflags", "+faststart", str(temporary)]
    subprocess.run(command, check=True, capture_output=True)
    media = verify_media(temporary, rows, timeline, ticks)
    media["encoding_vfr_arguments"] = mode
    media["input_timing_strategy"] = strategy
    os.replace(temporary, path)
    fsync_dir(output)
    atomic_json(checkpoint, {"identity": identity, "files": [{"path": path.name,
                "sha256": sha256(path), "size": path.stat().st_size}], "media": media, "command": command,
                "vfr_arguments": mode})
    return media


def check_source_assets(parent):
    assets = read_json(parent / "asset_manifest.json")["assets"]
    bags = [asset for asset in assets if asset["format"] == ".bag"]
    if not bags:
        raise ValueError("no_original_bag_assets")
    checked = []
    for asset in bags:
        path = local_path(asset["source_uri"])
        if path.is_symlink() or not path.is_file() or path.stat().st_size != asset["size"] or sha256(path) != asset["sha256"]:
            raise ValueError("original_bag_hash_mismatch")
        checked.append({"asset_id": asset["asset_id"], "sha256": asset["sha256"], "size": asset["size"]})
    return checked


def source_rows(parent, assets):
    rows = [json.loads(line) for line in (parent / "frame_mapping.jsonl").read_text().splitlines()]
    known = {asset["asset_id"] for asset in assets}
    for row in rows:
        if row["source_asset_id"] not in known or row["odom_source"]["source_asset_id"] not in known:
            raise ValueError("frame_source_asset_not_registered")
        if any(int(cloud["header_ns"]) > int(row["header_ns"]) for cloud in row["contributing_clouds"]):
            raise ValueError("future_cloud_in_parent_mapping")
        if int(row["odom_source"]["header_ns"]) > int(row["header_ns"]):
            raise ValueError("future_odom_in_parent_mapping")
    return rows


def code_snapshot(output):
    base = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), base / "video2data/common/lineage/client.py", base / "video2data/common/storage/local.py"]
    records = [{"path": file.relative_to(base).as_posix(), "size": file.stat().st_size,
                "sha256": sha256(file)} for file in sources]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        for record, file in zip(records, sources):
            bundle.writestr(record["path"], file.read_bytes())
    atomic_json(output / "code_manifest.json", records)
    atomic_bytes(output / "code_bundle.zip", buffer.getvalue())
    return digest(records)


def link_observation_files(parent, output, rows):
    """Only PNG/NPZ are linkable. Never copy-link published MP4/manifests/code."""
    for relative in sorted({row[key] for row in rows for key in ("over_shoulder", "global_top", "depth")}):
        source = safe_child(parent, relative)
        target = safe_child(output, relative)
        if source.suffix.lower() not in {".png", ".npz"}:
            raise ValueError("non_observation_hardlink_refused")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha256(target) != sha256(source):
                raise ValueError("resumed_observation_hash_mismatch")
            continue
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)


def _verify_code(output):
    records = read_json(output / "code_manifest.json")
    with zipfile.ZipFile(output / "code_bundle.zip") as archive:
        for row in records:
            if hashlib.sha256(archive.read(row["path"])).hexdigest() != row["sha256"]:
                raise ValueError("timeline_code_bundle_mismatch")
    if digest(records) != read_json(output / "dataset_manifest.json")["code_sha256"]:
        raise ValueError("timeline_code_digest_mismatch")


def verify(root, run_id, endpoint, require_lineage=True):
    root, run_id = Path(root), str(uuid.UUID(run_id))
    output = root / "published" / run_id
    manifest = read_json(output / "dataset_manifest.json")
    check_files(output, manifest["files"])
    parent = root / "published" / manifest["render_source_run_id"]
    parent_manifest = read_json(parent / "dataset_manifest.json")
    if sha256(parent / "dataset_manifest.json") != manifest["render_source_manifest_sha256"]:
        raise ValueError("parent_manifest_changed")
    check_files(parent, parent_manifest["files"])
    assets = check_source_assets(output)
    if assets != manifest["verified_source_bag_hashes"]:
        raise ValueError("source_asset_evidence_changed")
    original = source_rows(parent, read_json(parent / "asset_manifest.json")["assets"])
    expected_rows, timeline = source_timeline(original, manifest["parameters"]["source_end_ns"])
    rows = [json.loads(line) for line in (output / "frame_mapping.jsonl").read_text().splitlines()]
    if rows != expected_rows:
        raise ValueError("timeline_mapping_not_exact_parent_plus_timing")
    for row in rows:
        for key in ("over_shoulder", "global_top", "depth"):
            if sha256(safe_child(output, row[key])) != sha256(safe_child(parent, row[key])):
                raise ValueError("observation_bytes_changed")
    geometry = read_json(output / "geometry.json")
    if geometry["playback"] != timeline or geometry["render_source_run_id"] != manifest["render_source_run_id"]:
        raise ValueError("geometry_timeline_mismatch")
    media = {view: verify_media(output / (view + ".mp4"), rows, timeline)
             for view in ("over_shoulder", "global_top")}
    _verify_code(output)
    lineage = "pending"
    if require_lineage:
        run = query_run(endpoint, run_id)
        inputs, outputs = run.get("inputDatasetVersions", []), run.get("outputDatasetVersions", [])
        if run.get("state") != "COMPLETED" or len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("exact_timeline_run_not_completed_1_to_1")
        execution = run.get("facets", {}).get("drone_execution", {})
        if (execution.get("code_sha256") != manifest["code_sha256"] or
                execution.get("parameters_sha256") != manifest["parameters_sha256"] or
                execution.get("parent_run_id") != manifest["render_source_run_id"]):
            raise ValueError("exact_timeline_run_code_parameters_or_parent_mismatch")
        actual_input = inputs[0]["datasetVersionId"]
        if actual_input != manifest["render_source_dataset_version_id"]:
            raise ValueError("exact_parent_dataset_version_mismatch")
        out_id = outputs[0]["datasetVersionId"]
        if out_id["name"] != manifest["output_dataset"] or out_id["namespace"] != manifest["namespace"]:
            raise ValueError("timeline_output_identity_mismatch")
        version = query_dataset_version(endpoint, out_id)
        creator = version.get("createdByRun", {})
        if creator.get("id") != run_id:
            raise ValueError("timeline_output_creator_mismatch")
        graph = query_graph(endpoint, manifest["namespace"], JOB_NAME)
        found = {node.get("data", {}).get("name") for node in graph.get("graph", [])}
        if not {JOB_NAME, manifest["input_dataset"], manifest["output_dataset"]}.issubset(found):
            raise ValueError("timeline_graph_missing_nodes")
        lineage = "passed"
    report = {"run_id": run_id, "status": "passed" if lineage == "passed" else "pending_lineage",
              "files": "passed", "original_bag_hashes": assets, "parent_immutable": "passed",
              "frame_mapping": "passed", "code_bundle": "passed", "media": media,
              "lineage": lineage, "render_source_run_id": manifest["render_source_run_id"],
              "training_eligible": False, "duration_seconds": timeline["duration_seconds"],
              "unique_observation_frames": len(rows), "interpolation": False}
    atomic_json(root / "runs" / run_id / "reports/verification.json", report)
    return report


def export(root, source_run_id, endpoint, source_end_ns=None, resume_run_id=None):
    started = time.monotonic()
    root, source_run_id = Path(root).resolve(), str(uuid.UUID(source_run_id))
    parent = root / "published" / source_run_id
    parent_manifest = read_json(parent / "dataset_manifest.json")
    check_files(parent, parent_manifest["files"])
    parent_sha = sha256(parent / "dataset_manifest.json")
    source_assets = check_source_assets(parent)
    original = source_rows(parent, read_json(parent / "asset_manifest.json")["assets"])
    rows, timeline = source_timeline(original, source_end_ns)
    parent_run = query_run(endpoint, source_run_id)
    matches = [item["datasetVersionId"] for item in parent_run.get("outputDatasetVersions", [])
               if item["datasetVersionId"]["name"] == parent_manifest["output_dataset"]]
    if parent_run.get("state") != "COMPLETED" or len(matches) != 1:
        raise ValueError("parent_run_not_completed_or_exact_dataset_missing")
    run_id = str(uuid.UUID(resume_run_id)) if resume_run_id else str(uuid.uuid4())
    work = root / "runs" / run_id
    output = work / "publishing"
    parameters = {"source_end_ns": source_end_ns, "time_basis": "pointcloud_header_ns",
                  "source_manifest_sha256": parent_sha, "interpolation": False, "encoder": "libx264",
                  "time_base": "1/1000000", "fps_mode": "vfr", "vfr_arguments": vfr_arguments(),
                  "gpu_used": False}
    parameters["input_timing_strategy"] = input_timing_strategy(parameters["vfr_arguments"])
    with locked(work / "export.lock"):
        if resume_run_id:
            state = read_json(work / "state.json")
            if state["parameters"] != parameters or state["parent_run_id"] != source_run_id:
                raise ValueError("timeline_resume_identity_mismatch")
            if state["processing_status"] == "failed":
                raise ValueError("terminal_failed_run_requires_new_export")
            if state["publication_status"] == "passed":
                audit = Outbox(work / "outbox", endpoint).drain()
                state["lineage_status"] = "pending" if audit["pending"] else "passed"
                atomic_json(work / "state.json", state)
                return verify(root, run_id, endpoint, require_lineage=not audit["pending"])
            old_code = state["code_sha256"]
        else:
            output.mkdir(parents=True, exist_ok=False)
            old_code = None
        code_hash = code_snapshot(output)
        if old_code and old_code != code_hash:
            raise ValueError("timeline_resume_code_changed")
        state = {"run_id": run_id, "parent_run_id": source_run_id, "namespace": parent_manifest["namespace"],
                 "job_name": JOB_NAME, "input_dataset": parent_manifest["output_dataset"],
                 "input_datasets": [parent_manifest["output_dataset"]],
                 "batch_id": "source_timeline_" + source_run_id[:8], "code_sha256": code_hash,
                 "schema_base_url": "http://127.0.0.1:8098/schemas", "parameters": parameters,
                 "stage": "timeline_export", "processing_status": "running", "publication_status": "pending",
                 "lineage_status": "pending", "manifest_uri": None, "completed_frames": 0,
                 "requested_frames": len(rows), "render_source_run_id": source_run_id}
        atomic_json(work / "state.json", state)
        outbox = Outbox(work / "outbox", endpoint)
        if not resume_run_id:
            outbox.enqueue(make_event(state, "START")); outbox.drain()
        print(json.dumps({"run_id": run_id, "job": JOB_NAME, "source_run_id": source_run_id,
                          "unique_frames": len(rows), "duration_seconds": timeline["duration_seconds"]}), flush=True)
        try:
            link_observation_files(parent, output, rows)
            for filename in ("asset_manifest.json", "episode_manifest.json"):
                atomic_bytes(output / filename, (parent / filename).read_bytes())
            for filename in ("code_bundle.zip", "code_manifest.json", "dataset_manifest.json", "run_report.json"):
                if (parent / filename).exists():
                    atomic_bytes(output / ("render_source_" + filename), (parent / filename).read_bytes())
            atomic_bytes(output / "frame_mapping.jsonl", b"".join(canonical(row) + b"\n" for row in rows))
            identity = digest({"parameters": parameters, "code": code_hash, "parent": source_run_id})
            media = {}
            for view in ("over_shoulder", "global_top"):
                media[view] = encode_view(output, work, rows, view, timeline, identity)
            geometry = read_json(parent / "geometry.json")
            geometry.update(render_source_run_id=source_run_id, render_source_code_sha256=geometry["code_sha256"],
                            code_sha256=code_hash, playback=timeline,
                            timeline_export={"operator": JOB_NAME, "operator_version": OPERATOR_VERSION,
                                             "parameters": parameters, "renderer_rerun": False}, training_eligible=False)
            atomic_json(output / "geometry.json", geometry)
            atomic_json(output / "run_report.json", {"run_id": run_id, "batch_id": state["batch_id"],
                "render_source_run_id": source_run_id, "elapsed_seconds": time.monotonic() - started,
                "frame_count": len(rows), "playback": timeline, "media": media,
                "timings": {"export_through_full_media_decode_seconds": time.monotonic() - started},
                "meaning": "source_timestamp_video_export_only; source_renderer_not_reexecuted"})
            manifest = {"schema_version": "1.0", "run_id": run_id, "namespace": state["namespace"],
                "job_name": JOB_NAME, "input_dataset": state["input_dataset"], "input_datasets": state["input_datasets"],
                "render_source_run_id": source_run_id, "render_source_manifest_sha256": parent_sha,
                "render_source_dataset_version_id": matches[0], "verified_source_bag_hashes": source_assets,
                "output_dataset": "wyl_source_timeline_" + run_id, "episode_id": parent_manifest["episode_id"],
                "purpose": "review", "training_eligible": False, "frame_count": len(rows),
                "code_sha256": code_hash, "parameters_sha256": digest(parameters), "parameters": parameters,
                "playback": timeline, "files": inventory(output)}
            atomic_json(output / "dataset_manifest.json", manifest)
            published = root / "published" / run_id
            published.parent.mkdir(parents=True, exist_ok=True)
            os.rename(output, published)
            fsync_dir(published.parent)
            state.update(stage="published", processing_status="passed", publication_status="passed",
                         completed_frames=len(rows), manifest_uri=(published / "dataset_manifest.json").as_uri(),
                         manifest_sha256=sha256(published / "dataset_manifest.json"), elapsed_seconds=time.monotonic() - started)
            atomic_json(work / "state.json", state)
            outbox.enqueue(make_event(state, "COMPLETE", manifest["output_dataset"]))
            audit = outbox.drain()
            state["lineage_status"] = "pending" if audit["pending"] else "passed"
            atomic_json(work / "state.json", state)
            report = verify(root, run_id, endpoint, require_lineage=not audit["pending"])
            state["verification_status"] = report["status"]
            atomic_json(work / "state.json", state)
            print(json.dumps({"run_id": run_id, "published": str(published), "outbox": audit,
                              "verification": report["status"], "duration_seconds": timeline["duration_seconds"]}), flush=True)
            return report
        except Exception as exc:
            state["error_code"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            if state["publication_status"] == "passed":
                state["verification_status"] = "failed"  # Never contradict a terminal COMPLETE.
            else:
                state.update(stage="failed", processing_status="failed")
                outbox.enqueue(make_event(state, "FAIL")); outbox.drain()
            atomic_json(work / "state.json", state)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["export", "resume", "verify", "replay-lineage"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--source-run-id")
    parser.add_argument("--run-id")
    parser.add_argument("--source-end-ns", type=int)
    parser.add_argument("--endpoint", default="http://127.0.0.1:15000")
    args = parser.parse_args()
    if args.command in {"export", "resume"}:
        if not args.source_run_id or args.command == "resume" and not args.run_id:
            parser.error("--source-run-id is required; resume also needs --run-id")
        export(args.root, args.source_run_id, args.endpoint, args.source_end_ns,
               args.run_id if args.command == "resume" else None)
    elif args.command == "verify":
        print(json.dumps(verify(args.root, args.run_id, args.endpoint)))
    else:
        work = Path(args.root) / "runs" / str(uuid.UUID(args.run_id))
        audit = Outbox(work / "outbox", args.endpoint).drain()
        state = read_json(work / "state.json")
        state["lineage_status"] = "pending" if audit["pending"] else "passed"
        atomic_json(work / "state.json", state)
        report = verify(args.root, args.run_id, args.endpoint, require_lineage=not audit["pending"])
        state["verification_status"] = report["status"]
        atomic_json(work / "state.json", state)
        print(json.dumps({"outbox": audit, "verification": report["status"]}))


if __name__ == "__main__":
    main()

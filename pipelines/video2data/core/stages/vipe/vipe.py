import subprocess

import time


import os

import shutil

import signal


import sys

import queue
from concurrent.futures import ThreadPoolExecutor, as_completed

from pathlib import Path


import numpy as np


from video2data.core.shared.storage.local import atomic_json, sha256


from video2data.core.shared.runtime.gpu_runtime import gpu_environment
from video2data.core.shared.runtime import gpu_runtime
from video2data.core.shared.runtime.gpu_devices import (
    resolve_vipe_gpu_ids,
    resolve_vipe_workers,
    validate_gpu_memory,
)


from video2data.core.stages.vipe.shared import *
from video2data.core.stages.vipe.vipe_depth_entry import build_timeline
from video2data.core.shared.contracts.prediction_contract import artifact_mode, vipe_command


def run_logged(command, log_path, env, timeout):
    """Run one model process group with a bounded timeout and a dedicated log."""
    started = time.monotonic()
    with Path(log_path).open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        timed_out = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    return process.returncode, timed_out, time.monotonic() - started


def prediction_entry(source, seg, qc, out, output_stem, model):
    """Convert native ViPE depth/pose artifacts into the neutral prediction layout."""
    timeline_path = out / "timeline.npz"
    np.savez(timeline_path, **build_timeline(seg["start_frame"], seg["end_frame_exclusive"], qc["pts"]))
    shutil.rmtree(out / "prediction", ignore_errors=True)
    python = model.get("python") or sys.executable
    command = [str(python), str(Path(__file__).with_name("vipe_depth_entry.py")),
               "--artifacts", str(out), "--stem", output_stem,
               "--timeline", str(timeline_path), "--output", str(out / "prediction"),
               "--backend", "vipe"]
    stream = qc.get("stream") or {}
    width, height = stream.get("width"), stream.get("height")
    if type(width) is int and type(height) is int and width > 0 and height > 0:
        command += ["--source-size", str(height), str(width)]
    code, timed_out, seconds = run_logged(command, out / "prediction.log",
                                          gpu_environment(model),
                                          model.get("timeout_seconds", 1800))
    atomic_json(out / "prediction_invocation.json",
                dict(command=command, seconds=seconds, exit_code=code, timed_out=timed_out))
    if timed_out:
        raise ValueError("prediction_entry_timeout")
    if code:
        raise ValueError("prediction_entry_failed")
    manifest = out / "prediction" / "prediction.json"
    if not manifest.is_file():
        raise ValueError("prediction_manifest_missing")
    return {"prediction_manifest": f"{out.name}/prediction/prediction.json",
            "prediction_manifest_sha256": sha256(manifest)}


def run_vipe_shot(source, seg, qc, segment_dir, folder, model, cache, gpu_id, mode, long_edge):
    """Run one window on one GPU slot; cache keys stay independent of the GPU."""
    key = unit_id(seg)
    out = folder / key
    out.mkdir(parents=True, exist_ok=True)
    gpu_model = dict(model, gpu=gpu_id)
    with inference_video(source, seg, qc, segment_dir, out, long_edge=long_edge) as video:
        output_stem = video.stem
        command = vipe_command(gpu_model, video, out, mode)
        if gpu_model.get("python"):
            command = [gpu_model["python"], str(Path(__file__).with_name("vipe_entry.py"))] + command[1:]
        started = time.monotonic()
        p_exit, timed_out, elapsed = run_logged(command, out / "process.log",
                                                gpu_environment(gpu_model),
                                                gpu_model.get("timeout_seconds", 1800))
        atomic_json(out / "invocation.json", dict(command=command, seconds=elapsed,
                    exit_code=p_exit, model=gpu_model, artifact_mode=mode,
                    inference_long_edge=long_edge,
                    weights_manifest_sha256=sha256(gpu_model["weights_manifest"]),
                    source_sha256=source["sha256"], source_frame_range=[seg["start_frame"],seg["end_frame_exclusive"]],
                    input_role="temporary_inference_input" if "window_id" in seg else "legacy_segment",
                    output_stem=output_stem))
    if p_exit or timed_out:
        return dict(**unit_reference(seg), execution="failed", model_called=True, reason="vipe_timeout" if timed_out else "vipe_process_failed", exit_code=p_exit, log=f"{key}/process.log")
    try:
        pose = np.load(out / "pose" / (output_stem+".npz"), allow_pickle=False)
        intr = np.load(out / "intrinsics" / (output_stem+".npz"), allow_pickle=False)
        if not np.array_equal(pose["inds"], intr["inds"]):
            raise ValueError("pose_intrinsics_index_count_mismatch")
        validate_pose(pose["data"], intr["data"], pose["inds"], seg["end_frame_exclusive"]-seg["start_frame"])
        result = pose_result(pose["data"], intr["data"], pose["inds"]+seg["start_frame"], qc["pts"], "vipe_estimated")
        result=dict(result, **unit_reference(seg), model_called=True, intrinsics_units="pixels", output_stem=output_stem,
                    start_frame=seg["start_frame"], end_frame_exclusive=seg["end_frame_exclusive"],
                    artifact_mode=mode)
        if mode == "depth_pose":
            result.update(prediction_entry(source, seg, qc, out, output_stem, gpu_model))
        save_part(cache, out, result)
        return result
    except (ValueError, KeyError, OSError) as error:
        return dict(**unit_reference(seg), execution="failed", model_called=True,
                    reason=str(error) if isinstance(error, ValueError) else type(error).__name__)


def vipe_pose(source, segments, qc, segment_dir, folder, config):
    if not qc.get("readable"):
        return dict(execution="blocked", reason="video_not_readable")
    if not config["gpu_enabled"]:
        return dict(execution="blocked", reason="gpu_deferred_by_user", model_called=False, shots=[])
    if not units(segments):
        return dict(execution="blocked", reason="no_analysis_windows", model_called=False, shots=[])
    model = config["vipe"]
    if not model.get("commit") or not model.get("weights_manifest"):
        raise ValueError("vipe_version_and_weights_lock_required")
    long_edge = model.get("inference_long_edge", 0)
    if long_edge is None:
        long_edge = 0
    if type(long_edge) is not int or long_edge < 0:
        raise ValueError("invalid_inference_long_edge")
    mode = artifact_mode(model)
    gpu_ids = resolve_vipe_gpu_ids(model)
    workers_per_gpu = resolve_vipe_workers(model)
    unit_list = units(segments)
    shots = [None] * len(unit_list)
    pending = []
    for index, seg in enumerate(unit_list):
        key = unit_id(seg)
        out = folder / key
        out.mkdir(parents=True, exist_ok=True)
        cache=segment_cache(folder,source,seg,model,"vipe")
        saved=restore_part(cache,out,require_mode=mode)
        if saved is not None:
            shots[index]=saved
        else:
            pending.append((index,seg,cache))
    gpu_runtime.verify_weights(model["weights_manifest"])
    gpu_memory = {}
    if pending:
        gpu_memory = validate_gpu_memory(model)
        slot_count = len(gpu_ids) * workers_per_gpu
        slots = queue.Queue()
        for gpu_id in gpu_ids:
            for _ in range(workers_per_gpu):
                slots.put(gpu_id)

        def run_slot(index, seg, cache):
            gpu_id = slots.get()
            try:
                return index, run_vipe_shot(source, seg, qc, segment_dir, folder, model, cache,
                                            gpu_id, mode, long_edge)
            finally:
                slots.put(gpu_id)

        with ThreadPoolExecutor(max_workers=slot_count) as executor:
            futures = {executor.submit(run_slot, index, seg, cache): (index, seg)
                       for index, seg, cache in pending}
            for future in as_completed(futures):
                index, seg = futures[future]
                try:
                    _, shot = future.result()
                except Exception as error:
                    shot = dict(**unit_reference(seg), execution="failed", model_called=False,
                                reason=str(error) if isinstance(error, ValueError) else type(error).__name__)
                shots[index] = shot
    if any(shot is None for shot in shots):
        raise ValueError("vipe_shot_slot_empty")
    success = sum(s["execution"] == "succeeded" for s in shots)
    return dict(execution="succeeded" if success == len(shots) and shots else "failed", status="needs_review", model_called=bool(shots), model=model, shots=shots,
                attempted_segments=len(shots), successful_segments=success,
                gpu_ids=gpu_ids, workers_per_gpu=workers_per_gpu,
                gpu_memory=gpu_memory,
                unit_kind="analysis_window" if "windows" in segments else "legacy_segment",
                artifact_mode=mode,
                note="independent_window_coordinate_frames_not_stitched")

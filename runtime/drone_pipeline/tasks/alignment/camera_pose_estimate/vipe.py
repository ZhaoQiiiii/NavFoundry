

import subprocess

import time


import os

import signal


from pathlib import Path


import numpy as np


from common.storage.local import atomic_json, sha256


from deploy.models.gpu_runtime import gpu_environment
from deploy.models import gpu_runtime


from drone_pipeline.tasks.alignment.camera_pose_estimate.shared import *


def vipe_pose(source, segments, qc, segment_dir, folder, config):
    if source["kind"] == "spatialvid":
        return dict(execution="not_applicable", reason="preserve_source_pose")
    if not qc.get("readable"):
        return dict(execution="blocked", reason="video_not_readable")
    if not config["gpu_enabled"]:
        return dict(execution="blocked", reason="gpu_deferred_by_user", model_called=False, shots=[])
    if not units(segments):
        return dict(execution="blocked", reason="no_analysis_windows", model_called=False, shots=[])
    model = config["vipe"]
    if not model.get("commit") or not model.get("weights_manifest"):
        raise ValueError("vipe_version_and_weights_lock_required")
    gpu_runtime.verify_weights(model["weights_manifest"])
    shots = []
    for seg in units(segments):
        key = unit_id(seg)
        out = folder / key
        out.mkdir(parents=True, exist_ok=True)
        cache=segment_cache(folder,source,seg,model,"vipe")
        saved=restore_part(cache,out)
        if saved is not None:
            shots.append(saved);continue
        with inference_video(source, seg, qc, segment_dir, out) as video:
            output_stem = video.stem
            command = [model["executable"], "infer", str(video), "-p", "pose_only", "-o", str(out)]
            if model.get("python"):
                command = [model["python"], str(Path(__file__).with_name("vipe_entry.py"))] + command[1:]
            started = time.monotonic()
            with (out/"process.log").open("wb") as log:
                p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=gpu_environment(model),start_new_session=True)
                timed_out=False
                try:p.wait(timeout=model.get("timeout_seconds",1800))
                except subprocess.TimeoutExpired:
                    timed_out=True;os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            atomic_json(out / "invocation.json", dict(command=command, seconds=time.monotonic()-started,
                        exit_code=p.returncode, model=model, weights_manifest_sha256=sha256(model["weights_manifest"]),
                        source_sha256=source["sha256"], source_frame_range=[seg["start_frame"],seg["end_frame_exclusive"]],
                        input_role="temporary_inference_input" if "window_id" in seg else "legacy_segment",
                        output_stem=output_stem))
        if p.returncode or timed_out:
            shots.append(dict(**unit_reference(seg), execution="failed", model_called=True, reason="vipe_timeout" if timed_out else "vipe_process_failed", exit_code=p.returncode, log=f"{key}/process.log"))
            continue
        try:
            pose = np.load(out / "pose" / (output_stem+".npz"), allow_pickle=False)
            intr = np.load(out / "intrinsics" / (output_stem+".npz"), allow_pickle=False)
            if not np.array_equal(pose["inds"], intr["inds"]):
                raise ValueError("pose_intrinsics_index_count_mismatch")
            validate_pose(pose["data"], intr["data"], pose["inds"], seg["end_frame_exclusive"]-seg["start_frame"])
            result = pose_result(pose["data"], intr["data"], pose["inds"]+seg["start_frame"], qc["pts"], "vipe_estimated")
            result=dict(result, **unit_reference(seg), model_called=True, intrinsics_units="pixels", output_stem=output_stem,
                        start_frame=seg["start_frame"], end_frame_exclusive=seg["end_frame_exclusive"])
            shots.append(result);save_part(cache,out,result)
        except (ValueError, KeyError, OSError) as error:
            shots.append(dict(**unit_reference(seg), execution="failed", model_called=True,
                              reason=str(error) if isinstance(error, ValueError) else type(error).__name__))
    success = sum(s["execution"] == "succeeded" for s in shots)
    return dict(execution="succeeded" if success == len(shots) and shots else "failed", status="needs_review", model_called=bool(shots), model=model, shots=shots,
                attempted_segments=len(shots), successful_segments=success,
                unit_kind="analysis_window" if "windows" in segments else "legacy_segment",
                note="independent_window_coordinate_frames_not_stitched")


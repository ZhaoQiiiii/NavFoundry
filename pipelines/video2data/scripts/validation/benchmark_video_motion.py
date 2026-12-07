"""相机运动估计基线：资源身份、运行成本和失败原因的可复核记录。

`--preflight` 只读文件和环境，不执行模型；不带该参数时，仅在 GPU、FFmpeg
和模型身份都可用的情况下对有界短片运行既有 ViPE 命令，并保存位姿数量、
源帧对应和耗时。调用成功不等于几何准确：真实轨迹精度、生成几何可靠性和
训练收益分别标记为未评估，不能用“调用成功”替代。
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from video2data.common.storage.local import atomic_json, read_json, sha256

SCHEMA_VERSION = "video-motion-benchmark-v1"
SOURCE_KINDS = {"real", "generated", "unknown"}
TRUTH_KINDS = {"ground_truth", "source_estimated", "unknown", "none"}
DEFAULT_LIMITS = {"max_seconds": 10.0, "max_frames": 300, "timeout_seconds": 1800}
LIMITATIONS = [
    "pose_only_outputs_have_no_depth_flow_or_confidence",
    "runtime_success_is_not_geometric_accuracy",
    "source_reference_trajectories_are_estimates_unless_marked_ground_truth",
    "bounded_clips_do_not_establish_dataset_level_accuracy",
]


def timestamp():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def require_absolute(value, code):
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(code)
    return Path(value)


def load_manifest(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported_manifest_schema")
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("manifest_samples_required")
    seen, rows = set(), []
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("invalid_sample_record")
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("invalid_sample_id")
        if sample_id in seen:
            raise ValueError("duplicate_sample_id")
        seen.add(sample_id)
        if sample.get("source_kind") not in SOURCE_KINDS:
            raise ValueError("invalid_source_kind")
        video = require_absolute(sample.get("video"), "video_path_must_be_absolute")
        reference = sample.get("reference_trajectory")
        if reference is not None:
            if not isinstance(reference, dict):
                raise ValueError("invalid_reference_trajectory")
            require_absolute(reference.get("path"), "reference_path_must_be_absolute")
            if reference.get("truth", "unknown") not in TRUTH_KINDS:
                raise ValueError("invalid_reference_truth")
            reference = dict(reference, truth=reference.get("truth", "unknown"))
        rows.append(dict(sample, sample_id=sample_id, video=str(video), reference_trajectory=reference))
    limits = DEFAULT_LIMITS | (payload.get("limits") or {})
    if not 0 < float(limits["max_seconds"]) <= 120 or not 1 <= int(limits["max_frames"]) <= 10000:
        raise ValueError("invalid_benchmark_limits")
    vipe = payload.get("vipe") or {}
    if not isinstance(vipe, dict):
        raise ValueError("invalid_vipe_config")
    data_roots = payload.get("data_roots") or []
    if not isinstance(data_roots, list):
        raise ValueError("invalid_data_roots")
    for root in data_roots:
        require_absolute(root, "data_root_must_be_absolute")
    return dict(payload, samples=rows, vipe=vipe, limits=limits, data_roots=data_roots)


def probe_vipe(vipe):
    missing = []
    executable = vipe.get("executable")
    executable_row = {"path": executable, "resolved": None, "exists": False, "executable": False}
    if executable:
        resolved = shutil.which(executable) if os.sep not in executable else executable
        executable_row.update(resolved=resolved, exists=bool(resolved and Path(resolved).is_file()),
                              executable=bool(resolved and os.access(resolved, os.X_OK)))
    if not executable_row["executable"]:
        missing.append("vipe_executable_missing")
    python = vipe.get("python")
    python_row = {"path": python, "resolved": None, "exists": False}
    if python:
        python_row["resolved"] = shutil.which(python) if os.sep not in python else python
        python_row["exists"] = bool(python_row["resolved"] and Path(python_row["resolved"]).is_file())
        if not python_row["exists"]:
            missing.append("vipe_python_missing")
    commit = vipe.get("commit")
    if not isinstance(commit, str) or not commit.strip():
        missing.append("vipe_commit_missing")
    weights = vipe.get("weights_manifest")
    weights_row = {"path": weights, "exists": False, "sha256": None}
    if weights and Path(weights).is_file():
        weights_row.update(exists=True, sha256=sha256(weights))
    else:
        missing.append("vipe_weights_manifest_missing")
    return dict(configured=bool(vipe), executable=executable_row, python=python_row, commit=commit,
                weights_manifest=weights_row, identity_complete=not missing, missing=missing)


def probe_gpu():
    command = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version",
               "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return {"available": False, "reason": "nvidia_smi_unavailable", "devices": []}
    if result.returncode:
        return {"available": False, "reason": "nvidia_smi_failed", "devices": []}
    devices = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 5:
            devices.append(dict(index=parts[0], name=parts[1], memory_total_mb=parts[2],
                                memory_free_mb=parts[3], driver=parts[4]))
    return {"available": bool(devices), "reason": None if devices else "no_gpu_devices", "devices": devices}


def probe_ffmpeg():
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return {"available": False, "version": None}
    return {"available": result.returncode == 0,
            "version": result.stdout.splitlines()[0] if result.stdout else None}


def probe_disk(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    return {"path": str(path), "total_bytes": usage.total, "free_bytes": usage.free}


def directory_bytes(root):
    path = Path(root)
    total, files = 0, 0
    if path.is_dir():
        for item in path.rglob("*"):
            if item.is_symlink() or not item.is_file():
                continue
            total += item.stat().st_size
            files += 1
    return {"path": str(path), "exists": path.is_dir(), "files": files, "bytes": total}


def sample_rows(manifest):
    rows = []
    for sample in manifest["samples"]:
        video = Path(sample["video"])
        missing = []
        video_row = {"path": str(video), "exists": video.is_file(), "size": None, "sha256": None}
        if video_row["exists"]:
            video_row["size"] = video.stat().st_size
            video_row["sha256"] = sha256(video)
        else:
            missing.append("video_missing")
        reference = sample.get("reference_trajectory")
        reference_row = None
        if reference is not None:
            reference_path = Path(reference["path"])
            reference_row = {"path": str(reference_path), "truth": reference["truth"],
                             "exists": reference_path.is_file(), "sha256": None}
            if reference_row["exists"]:
                reference_row["sha256"] = sha256(reference_path)
            else:
                missing.append("reference_trajectory_missing")
        rows.append(dict(sample_id=sample["sample_id"], source_kind=sample["source_kind"],
                         video=video_row, reference_trajectory=reference_row,
                         preflight={"ok": not missing, "missing": missing}))
    return rows


def run_preflight(manifest_path, output_dir, manifest=None):
    manifest = manifest or load_manifest(manifest_path)
    output_dir = Path(output_dir)
    environment = {
        "vipe": probe_vipe(manifest["vipe"]),
        "gpu": probe_gpu(),
        "ffmpeg": probe_ffmpeg(),
        "disk": probe_disk(output_dir),
        "python": platform.python_version(),
        "data_roots": [directory_bytes(root) for root in manifest["data_roots"]],
    }
    inference_missing = list(environment["vipe"]["missing"])
    if not environment["gpu"]["available"]:
        inference_missing.append("gpu_unavailable")
    if not environment["ffmpeg"]["available"]:
        inference_missing.append("ffmpeg_unavailable")
    report = dict(
        schema_version=SCHEMA_VERSION, mode="preflight", inference_run=False, created_at=timestamp(),
        manifest={"path": str(Path(manifest_path).resolve()), "sha256": sha256(manifest_path)},
        environment=environment, samples=sample_rows(manifest),
        ok=environment["vipe"]["identity_complete"],
        inference={"ready": not inference_missing, "missing": inference_missing},
        evaluation={"real_trajectory_accuracy": "not_evaluated",
                    "generated_geometry_reliability": "not_evaluated",
                    "training_benefit": "not_evaluated"},
        limitations=LIMITATIONS,
    )
    atomic_json(output_dir / "benchmark_report.json", report)
    return report


def bounded_frame_range(pts, max_seconds, max_frames=None):
    if not pts:
        raise ValueError("missing_pts")
    deadline = float(pts[0]) + float(max_seconds)
    end = len(pts)
    for index, value in enumerate(pts):
        if value >= deadline:
            end = index
            break
    end = max(1, end)
    if max_frames:
        end = min(end, int(max_frames))
    return 0, end


def model_command(vipe, clip, output):
    args = ["infer", str(clip), "-p", "pose_only", "-o", str(output)]
    if vipe.get("python"):
        entry = Path(__file__).resolve().parents[4] / "pipelines/video2data/tasks/alignment/camera_pose_estimate/vipe_entry.py"
        return [vipe["python"], str(entry), *args]
    return [vipe["executable"], *args]


def run_one_sample(sample, manifest, output_dir):
    from video2data.common.io.video import extract_clip, probe
    import numpy as np
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        _, pts = probe(Path(sample["video"]))
        start, end = bounded_frame_range(pts, manifest["limits"]["max_seconds"], manifest["limits"]["max_frames"])
        clip = output_dir / "bounded_input.mp4"
        extract_clip(Path(sample["video"]), clip, start, end)
        model_dir = output_dir / "model"
        command = model_command(manifest["vipe"], clip, model_dir)
        with (output_dir / "process.log").open("wb") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                     timeout=manifest["limits"]["timeout_seconds"])
        seconds = time.monotonic() - started
        pose_file = next((model_dir / "pose").glob("*.npz"), None)
        if process.returncode or pose_file is None:
            return {"status": "failed", "reason": "vipe_process_failed" if process.returncode else "pose_output_missing",
                    "exit_code": process.returncode, "seconds": seconds, "command": command}
        pose = np.load(pose_file, allow_pickle=False)
        indexes = [int(i) for i in pose["inds"]]
        return {"status": "succeeded", "exit_code": 0, "seconds": seconds, "command": command,
                "clip": {"start_frame": start, "end_frame_exclusive": end, "frame_count": end - start,
                         "start_pts": pts[start], "end_pts": pts[end - 1]},
                "pose_count": len(indexes),
                "source_frame_range": [start + min(indexes), start + max(indexes)] if indexes else None,
                "evidence_limits": ["pose_only_no_depth_flow_or_confidence"],
                "output": str(model_dir)}
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return {"status": "failed", "reason": str(error) if isinstance(error, ValueError) else type(error).__name__,
                "seconds": time.monotonic() - started}


def run_benchmark(manifest_path, output_dir, manifest=None):
    manifest = manifest or load_manifest(manifest_path)
    report = run_preflight(manifest_path, output_dir, manifest=manifest)
    report.update(mode="run", created_at=timestamp())
    gpu = report["environment"]["gpu"]
    for sample, row in zip(manifest["samples"], report["samples"]):
        if not gpu["available"]:
            run = {"status": "skipped_gpu_unavailable", "reason": gpu.get("reason") or "gpu_unavailable"}
        elif not row["preflight"]["ok"]:
            run = {"status": "skipped_invalid_input", "reason": row["preflight"]["missing"]}
        elif not report["environment"]["vipe"]["identity_complete"]:
            run = {"status": "skipped_model_identity_incomplete", "reason": report["environment"]["vipe"]["missing"]}
        else:
            run = run_one_sample(sample, manifest, Path(output_dir) / "runs" / sample["sample_id"])
        row["run"] = run
        if run.get("status") == "succeeded":
            report["inference_run"] = True
    atomic_json(Path(output_dir) / "benchmark_report.json", report)
    return report


def compare_reports(baseline_path, candidate_path):
    """比较同一冻结清单上的两次报告；不同清单不能互相比较。"""
    baseline = read_json(baseline_path)
    candidate = read_json(candidate_path)
    if baseline.get("manifest", {}).get("sha256") != candidate.get("manifest", {}).get("sha256"):
        raise ValueError("benchmark_manifest_mismatch")
    def indexed(report):
        return {row["sample_id"]: row for row in report.get("samples", [])}
    left, right = indexed(baseline), indexed(candidate)
    samples = []
    for sample_id in sorted(set(left) | set(right)):
        base, cand = left.get(sample_id), right.get(sample_id)
        samples.append({
            "sample_id": sample_id,
            "baseline_status": (base or {}).get("run", {}).get("status") if base else None,
            "candidate_status": (cand or {}).get("run", {}).get("status") if cand else None,
            "baseline_pose_count": ((base or {}).get("run") or {}).get("pose_count"),
            "candidate_pose_count": ((cand or {}).get("run") or {}).get("pose_count"),
            "baseline_seconds": ((base or {}).get("run") or {}).get("seconds"),
            "candidate_seconds": ((cand or {}).get("run") or {}).get("seconds"),
        })
    succeeded = sum(row["candidate_status"] == "succeeded" for row in samples)
    return {"schema_version": "video-motion-comparison-v1", "same_manifest": True,
            "samples": samples, "candidate_runs_succeeded": succeeded,
            "status": "observed" if succeeded else "not_evaluated",
            "note": "runtime success is not geometric accuracy; ATE/RPE requires verified ground truth"}


def summarize_derived(derived_dir):
    """汇总派生候选的覆盖率、复核负担与未评估项，不重新推理。"""
    derived_dir = Path(derived_dir)
    report = read_json(derived_dir / "report.json")
    eligibility = read_json(derived_dir / "eligibility.json")
    profiles = {}
    for sample in eligibility.get("samples", []):
        for name, value in sample.get("profiles", {}).items():
            entry = profiles.setdefault(name, {"candidate": 0, "eligible": 0})
            entry["candidate"] += int(value.get("candidate", False))
            entry["eligible"] += int(value.get("eligible", False))
    windows = sum(len(sample.get("windows", [])) for sample in eligibility.get("samples", []))
    tasks = sum(len(sample.get("tasks", [])) for sample in eligibility.get("samples", []))
    return {"schema_version": "wam-derived-summary-v1",
            "samples": len(eligibility.get("samples", [])),
            "windows": windows, "tasks": tasks, "profiles": profiles,
            "human_review_burden": {"windows": windows, "tasks": tasks},
            "counts": report.get("counts"), "seconds": report.get("seconds"),
            "hdf5_contract_comparison": report.get("hdf5_contract_comparison"),
            "real_trajectory_accuracy": "not_evaluated",
            "generated_geometry_reliability": "not_evaluated",
            "vla_instruction_goal_human_pass_rate": "not_evaluated",
            "planner_effect": "not_evaluated",
            "training_benefit": "not_evaluated"}


def trajectory_errors(reference, estimate, alignment="umeyama", with_scale=False):
    """ATE/RPE 的受控数学实现；报告时必须记录对齐协议与真值来源。"""
    reference = np.asarray(reference, dtype=float)
    estimate = np.asarray(estimate, dtype=float)
    if reference.shape != estimate.shape or reference.ndim != 2 or reference.shape[1] != 3 or len(reference) < 2:
        raise ValueError("trajectory_shape_invalid")
    aligned = estimate.copy()
    if alignment == "umeyama":
        reference_mean, estimate_mean = reference.mean(axis=0), estimate.mean(axis=0)
        centered = estimate - estimate_mean
        covariance = centered.T @ (reference - reference_mean) / len(reference)
        left, singular, right = np.linalg.svd(covariance)
        rotation = right.T @ left.T
        if np.linalg.det(rotation) < 0:
            right[-1] *= -1
            rotation = right.T @ left.T
        scale = (singular.sum() * len(reference) / (centered ** 2).sum()) if with_scale else 1.0
        aligned = scale * centered @ rotation.T + reference_mean
    elif alignment != "none":
        raise ValueError("unknown_alignment")
    ate = float(np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=1))))
    rpe = float(np.sqrt(np.mean(np.sum((np.diff(aligned, axis=0) - np.diff(reference, axis=0)) ** 2, axis=1))))
    return {"alignment": alignment, "with_scale": with_scale,
            "ate_rmse": ate, "rpe_translation_rmse": rpe}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark camera-motion estimation on bounded clips.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preflight", action="store_true", help="check resource identity without inference")
    parser.add_argument("--compare-with", help="baseline report over the same frozen manifest")
    args = parser.parse_args(argv)
    try:
        report = (run_preflight if args.preflight else run_benchmark)(args.manifest, args.output)
        if args.compare_with:
            path = Path(args.output) / "benchmark_report.json"
            report["comparison"] = compare_reports(args.compare_with, path)
            atomic_json(path, report)
    except ValueError as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps({"report": str(Path(args.output) / "benchmark_report.json"),
                      "mode": report["mode"], "ok": report["ok"],
                      "inference_run": report["inference_run"]}, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

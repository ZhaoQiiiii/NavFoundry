#!/usr/bin/env python3
"""vipe long-video memory stress test (GPU + host RAM + keyframe ceiling).

Runs vipe's *production* path (``vipe_runner.run_single``) on one video at an
increasing frame budget, and measures, per trial:

  - peak GPU memory of the worker PID (nvidia-smi per-process, INCLUDING the
    CUDA context + cudnn + all libs -- i.e. the number that actually decides
    whether you OOM, not just torch's allocator counters),
  - peak torch reserved/allocated (allocator-only, for cross-checking),
  - peak host RSS (the CachedVideoStream raw-frame cache is the real first
    wall on long video -- see vipe/pipeline/default.py:113),
  - SLAM keyframe count (the ``slam.buffer=1024`` hard ceiling: once keyframes
    approach ~1008 the buffer overflows with IndexError, regardless of VRAM).

Each trial runs in its own subprocess so a CUDA OOM (RuntimeError) or a host
OOM (SIGKILL by the OOM killer) cannot poison the rest of the sweep. A monitor
thread flushes peaks to a per-trial sidecar JSON every second, so even a
SIGKILLed trial leaves its last-seen peaks on disk.

USAGE (run this ON the A800 box, not here -- this dev box is a 6GB 1660 Ti):

    # pick the longest video among the first 60 manifest entries and sweep it
    .venv/bin/python tests/vipe/stress_test_vipe_memory.py --gpu 0

    # force a specific video, custom frame ladder
    .venv/bin/python tests/vipe/stress_test_vipe_memory.py \
        --video /manifold-obs/.../video/XXXX.mp4 \
        --frames 300,600,1200,2400,4800 --gpu 1

Two A800s: run two instances with --gpu 0 and --gpu 1 to test in parallel.
Results land in --outdir (default tests/vipe/_vipe_stress/), one JSON per trial
plus a printed summary table + wall diagnosis at the end.

This is a MANUAL GPU tool, not a pytest test -- the filename uses the repo's
``smoke_test_`` / ``stress_test_`` prefix convention so pytest's ``*_test.py``
collector skips it (importing it has no test functions and needs an A800).
"""

import argparse
import importlib.util
import json
import os
import sys
import time
import threading
import subprocess
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = "/manifold-obs/world_model_data/self_built/web_walking/raw_data/video_manifest.jsonl"
DEFAULT_VIPE_ROOT = str(REPO_ROOT / "submodules" / "vipe")
VIPE_RUNNER_PATH = REPO_ROOT / "wm_pipeline" / "tasks" / "annotation" / "camera_pose" / "utils" / "vipe_runner.py"

def human_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0:
            return f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}PiB"


def classify_scale_consistency(scales, tol=0.05):
    """Decide SE3 vs Sim3 from inter-chunk Umeyama scale factors.

    Returns ("SE3", stats) if every seam scale is within tol of 1.0 (chunks
    share a metric scale -> rigid stitching is safe), else ("Sim3", stats).
    """
    vals = [float(s) for s in scales if s is not None]
    if not vals:
        return "SE3", {"n": 0, "mean": 1.0, "min": 1.0, "max": 1.0, "max_dev": 0.0}
    devs = [abs(v - 1.0) for v in vals]
    stats = {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "min": min(vals),
        "max": max(vals),
        "max_dev": max(devs),
    }
    return ("SE3" if stats["max_dev"] < tol else "Sim3"), stats


def read_jsonl(path: str, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def probe_video(video_path: str) -> dict:
    """Read container metadata only (no full decode): frames, fps, resolution."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"video_path": video_path, "ok": False, "n_frames": 0, "fps": 0.0, "w": 0, "h": 0}
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    minutes = (n_frames / fps / 60.0) if fps > 0 else 0.0
    return {"video_path": video_path, "ok": n_frames > 0, "n_frames": n_frames,
            "fps": round(fps, 2), "w": w, "h": h, "minutes": round(minutes, 2)}


def gpu_pid_mem_mib(pid: int) -> int:
    """Per-process GPU memory (MiB) from nvidia-smi -- includes CUDA context.

    Returns 0 if the pid isn't listed yet, or -1 if per-process accounting is
    unavailable on this box (so the caller can fall back to torch counters).
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=10,
        ).decode()
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return -1
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
            try:
                return int(float(parts[1]))
            except ValueError:
                return 0
    return 0


# =====================================================================
# CHILD: one trial, runs in its own subprocess (mode --child).
# =====================================================================

def _child_main(child_args: dict) -> None:
    """Run ONE (video, frame_budget) trial. Designed to be killed safely.

    Writes a sidecar JSON at child_args['sidecar'] and keeps it updated every
    second by the monitor thread, so a host-OOM SIGKILL still leaves the last
    observed peaks on disk. On clean completion, writes the final record with
    status=ok / oom_cuda / error and the SLAM keyframe count.
    """
    import torch

    sidecar = Path(child_args["sidecar"])
    pid = os.getpid()
    budget_frames = child_args["budget_frames"]

    # Shared, monitor-updated record. Start as 'running' so a SIGKILL leaves a
    # truthful status (the parent rewrites killed trials to 'oom_host').
    rec = {
        "video_path": child_args["video_path"],
        "video_id": child_args.get("video_id", ""),
        "budget_frames": budget_frames,
        "frame_start": child_args["frame_start"],
        "frame_skip": child_args["frame_skip"],
        "pipeline": child_args["pipeline"],
        "status": "running",
        "pid": pid,
        "peak_gpu_pid_mib": 0,       # nvidia-smi per-pid (incl. CUDA context)
        "peak_torch_reserved_mib": 0,
        "peak_torch_alloc_mib": 0,
        "peak_host_rss_mib": 0,
        "gpu_pid_supported": True,
        "n_keyframes": None,
        "n_frames_out": None,
        "seconds": None,
        "error": None,
    }

    def flush():
        tmp = sidecar.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=2)
        tmp.replace(sidecar)

    flush()

    import psutil
    proc = psutil.Process(pid)
    stop_evt = threading.Event()

    def monitor():
        while not stop_evt.is_set():
            try:
                rss = proc.memory_info().rss // (1024 * 1024)
                rec["peak_host_rss_mib"] = max(rec["peak_host_rss_mib"], rss)
                if torch.cuda.is_available():
                    resv = torch.cuda.max_memory_reserved() // (1024 * 1024)
                    allo = torch.cuda.max_memory_allocated() // (1024 * 1024)
                    rec["peak_torch_reserved_mib"] = max(rec["peak_torch_reserved_mib"], resv)
                    rec["peak_torch_alloc_mib"] = max(rec["peak_torch_alloc_mib"], allo)
                g = gpu_pid_mem_mib(pid)
                if g < 0:
                    rec["gpu_pid_supported"] = False
                elif g > 0:
                    rec["peak_gpu_pid_mib"] = max(rec["peak_gpu_pid_mib"], g)
                flush()
            except Exception:
                pass
            stop_evt.wait(1.0)

    mon = threading.Thread(target=monitor, daemon=True)
    mon.start()

    # Hook SLAMSystem.run to recover keyframe count even though run_single
    # only returns poses/intrinsics. We read buffer.n_frames right after the
    # SLAM pass (it is the keyframe count before infill resets it).
    sys.path.insert(0, child_args["vipe_root"])
    try:
        from vipe.slam.system import SLAMSystem  # type: ignore

        _orig_run = SLAMSystem.run

        def _patched_run(self, *a, **k):
            out = _orig_run(self, *a, **k)
            try:
                rec["n_keyframes"] = int(self.buffer.n_frames)
            except Exception:
                pass
            return out

        SLAMSystem.run = _patched_run  # type: ignore
    except Exception as e:
        rec["error"] = f"keyframe-hook failed (non-fatal): {e}"

    # Import the production runner by file path (its package has no __init__
    # chain we want to trigger under this venv).
    import importlib.util

    spec = importlib.util.spec_from_file_location("vipe_runner", str(VIPE_RUNNER_PATH))
    vipe_runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vipe_runner)  # type: ignore

    work_dir = Path(child_args["outdir"]) / "_work" / f"{child_args['trial_id']}"
    t0 = time.time()
    try:
        extrinsic, intrinsic, w, h = vipe_runner.run_single(
            Path(child_args["video_path"]),
            work_dir,
            vipe_root=child_args["vipe_root"],
            pipeline=child_args["pipeline"],
            frame_start=child_args["frame_start"],
            frame_end=child_args["frame_end"],
            frame_skip=child_args["frame_skip"],
            cached=False,
            vipe_overrides=child_args.get("vipe_overrides") or {},
            chunk_size=child_args.get("chunk_size", 0),
            overlap=child_args.get("overlap", 81),
            clip_align=child_args.get("clip_align", 81),
        )
        rec["status"] = "ok"
        rec["n_frames_out"] = int(extrinsic.shape[0])
        rec["out_w"], rec["out_h"] = int(w), int(h)
    except RuntimeError as e:
        msg = str(e)
        rec["status"] = "oom_cuda" if "out of memory" in msg.lower() else "error"
        rec["error"] = msg[:2000]
    except Exception as e:
        rec["status"] = "error"
        rec["error"] = (str(e) + "\n" + traceback.format_exc())[:2000]
    finally:
        rec["seconds"] = round(time.time() - t0, 1)
        stop_evt.set()
        mon.join(timeout=3.0)
        # One last per-pid GPU read before we exit (best effort).
        g = gpu_pid_mem_mib(pid)
        if g > 0:
            rec["peak_gpu_pid_mib"] = max(rec["peak_gpu_pid_mib"], g)
        flush()


# =====================================================================
# PARENT: orchestrate the sweep.
# =====================================================================

def diagnose_scale(args, meta):
    """Run each planned chunk as an independent whole-video SLAM, then report
    the inter-chunk Umeyama scale distribution to decide SE3 vs Sim3.

    Reuses run_single(chunk_size=0) per window so no extra vipe hooks needed.
    """
    import numpy as np

    sys.path.insert(0, args.vipe_root)
    spec = importlib.util.spec_from_file_location("vipe_runner", str(VIPE_RUNNER_PATH))
    vipe_runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vipe_runner)  # type: ignore
    from wm_pipeline.tasks.annotation.camera_pose.utils import pose_align

    total = meta["n_frames"] // max(1, args.frame_skip)
    chunks = pose_align.plan_chunks(total, args.chunk_size, args.overlap, args.clip_align)
    overlap = (chunks[0][1] - chunks[1][0]) if len(chunks) > 1 else 0
    print(f"Scale diagnosis: {len(chunks)} chunks, overlap={overlap} "
          f"(chunk_size={args.chunk_size}, clip_align={args.clip_align})")
    if len(chunks) < 2:
        print("  <2 chunks; scale diagnosis N/A (single-chunk video).")
        return

    per_chunk_centers = []
    for k, (cs, ce) in enumerate(chunks):
        work = Path(args.outdir) / "_scale_work" / f"chunk{k:03d}"
        extr, _, _, _ = vipe_runner.run_single(
            Path(meta["video_path"]), work,
            vipe_root=args.vipe_root, pipeline=args.pipeline,
            frame_start=args.frame_start + cs * args.frame_skip,
            frame_end=args.frame_start + ce * args.frame_skip,
            frame_skip=args.frame_skip, chunk_size=0,
            vipe_overrides=json.loads(args.vipe_overrides) if args.vipe_overrides else {},
        )
        per_chunk_centers.append(np.asarray(extr)[:, :3, 3])
        print(f"  chunk {k}: {extr.shape[0]} frames")

    scales = []
    for k in range(1, len(per_chunk_centers)):
        dst = per_chunk_centers[k - 1][-overlap:]
        src = per_chunk_centers[k][:overlap]
        _, s = pose_align.umeyama_align(src, dst, with_scale=True)
        scales.append(s)
        print(f"  seam {k-1}->{k}: scale={s:.4f}")

    verdict, stats = classify_scale_consistency(scales)
    print(f"\nSCALE VERDICT: {verdict}  (max_dev={stats['max_dev']:.4f}, "
          f"mean={stats['mean']:.4f}, n={stats['n']})")
    print("  -> stitch_chunks uses rigid SE3; verdict=SE3 confirms it's safe. "
          "verdict=Sim3 means upgrade stitch to apply per-seam scale.")
    (Path(args.outdir) / "scale_diagnosis.json").write_text(
        json.dumps({"verdict": verdict, "stats": stats, "scales": scales}, indent=2))


def pick_video(args) -> dict:
    """Resolve which video to sweep + its probed metadata."""
    if args.video:
        meta = probe_video(args.video)
        meta["video_id"] = ""
        if not meta["ok"]:
            sys.exit(f"Cannot open --video {args.video}")
        return meta

    rows = read_jsonl(args.manifest, limit=args.scan)
    if not rows:
        sys.exit(f"No rows in manifest {args.manifest}")
    print(f"Probing {len(rows)} manifest entries to pick the longest video...")
    best = None
    for r in rows:
        vp = r.get("video_path") or r.get("file_path")
        if not vp or not os.path.exists(vp):
            continue
        meta = probe_video(vp)
        if not meta["ok"]:
            continue
        meta["video_id"] = r.get("video_id", "")
        if best is None or meta["n_frames"] > best["n_frames"]:
            best = meta
    if best is None:
        sys.exit("No openable video found in scanned manifest entries.")
    print(f"Picked longest: {best['video_path']}  "
          f"({best['n_frames']} frames, {best['minutes']}min, {best['w']}x{best['h']})")
    return best


def build_ladder(args, meta: dict) -> list[int]:
    """Frame budgets to sweep, clamped to the video's true length."""
    n = meta["n_frames"]
    if args.frames:
        ladder = sorted({int(x) for x in args.frames.split(",") if x.strip()})
    else:
        ladder = [300, 600, 1200, 2400, 4800, 9600]
    ladder = [f for f in ladder if f <= n]
    if not ladder or ladder[-1] < n:
        ladder.append(n)  # always include the full video as the final trial
    return sorted(set(ladder))


def run_trial(args, meta: dict, budget: int, idx: int) -> dict:
    """Launch one child subprocess for a given frame budget, wait, harvest."""
    trial_id = f"{idx:02d}_f{budget}"
    sidecar = Path(args.outdir) / f"trial_{trial_id}.json"
    frame_end = min(meta["n_frames"], args.frame_start + budget * args.frame_skip)

    child_args = {
        "video_path": meta["video_path"],
        "video_id": meta.get("video_id", ""),
        "budget_frames": budget,
        "frame_start": args.frame_start,
        "frame_end": frame_end,
        "frame_skip": args.frame_skip,
        "pipeline": args.pipeline,
        "vipe_root": args.vipe_root,
        "vipe_overrides": json.loads(args.vipe_overrides) if args.vipe_overrides else {},
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "clip_align": args.clip_align,
        "outdir": args.outdir,
        "sidecar": str(sidecar),
        "trial_id": trial_id,
    }
    payload = json.dumps(child_args)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    print(f"\n=== trial {trial_id}: frames<= {budget} "
          f"(end={frame_end}) on GPU {args.gpu} ===")
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", payload]
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=env)
    rc = proc.wait()
    wall = round(time.time() - t0, 1)

    # Harvest the sidecar the child left behind.
    if sidecar.exists():
        rec = json.loads(sidecar.read_text())
    else:
        rec = {"budget_frames": budget, "status": "no_sidecar"}
    rec["return_code"] = rc
    rec["wall_seconds"] = wall

    # A negative rc means killed by signal. -9 (SIGKILL) on a memory-heavy
    # trial is almost always the host OOM killer -> reclassify.
    if rc < 0:
        sig = -rc
        if rec.get("status") == "running":
            rec["status"] = "oom_host" if sig == 9 else f"killed_sig{sig}"
        rec["killed_signal"] = sig

    Path(sidecar).write_text(json.dumps(rec, indent=2))
    g = rec.get("peak_gpu_pid_mib", 0)
    gpu_str = (f"{g} MiB ({human_bytes(g * 1024 * 1024)})"
               if rec.get("gpu_pid_supported", True) and g
               else f"torch~{rec.get('peak_torch_reserved_mib', 0)} MiB (per-pid n/a)")
    print(f"    status={rec['status']}  keyframes={rec.get('n_keyframes')}  "
          f"GPU peak={gpu_str}  host RSS peak={rec.get('peak_host_rss_mib', 0)} MiB  "
          f"wall={wall}s")
    return rec


def diagnose(records: list[dict]) -> None:
    """Print summary table + which wall is hit first as length grows."""
    print("\n" + "=" * 92)
    print("SUMMARY  (vipe long-video memory stress test)")
    print("=" * 92)
    hdr = f"{'frames':>8} {'status':>10} {'kf':>5} {'GPU MiB':>9} {'host MiB':>9} {'wall s':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in records:
        print(f"{r.get('budget_frames', 0):>8} {r.get('status', '?'):>10} "
              f"{str(r.get('n_keyframes')):>5} {r.get('peak_gpu_pid_mib', 0):>9} "
              f"{r.get('peak_host_rss_mib', 0):>9} {r.get('wall_seconds', 0):>8}")

    ok = [r for r in records if r.get("status") == "ok"]
    print("\nDIAGNOSIS")
    print("-" * 92)

    # Wall 1: keyframe ceiling (slam.buffer, default 1024).
    if ok:
        kf = [(r["budget_frames"], r["n_keyframes"]) for r in ok if r.get("n_keyframes")]
        if len(kf) >= 2:
            (f0, k0), (f1, k1) = kf[0], kf[-1]
            slope = (k1 - k0) / max(f1 - f0, 1)  # keyframes per input frame
            if slope > 0:
                frames_to_1008 = f0 + (1008 - k0) / slope
                print(f"[Wall 1 | keyframe ceiling] ~{slope:.3f} keyframes/frame. "
                      f"slam.buffer=1024 overflows (~1008 kf) at ~{int(frames_to_1008)} "
                      f"input frames. Beyond that vipe crashes with IndexError "
                      f"regardless of VRAM -> split video or raise slam.buffer / "
                      f"slam.filter_thresh.")

    # Wall 2: GPU growth.
    gpu_pts = [(r["budget_frames"], r["peak_gpu_pid_mib"]) for r in ok if r.get("peak_gpu_pid_mib")]
    if len(gpu_pts) >= 2:
        (f0, g0), (f1, g1) = gpu_pts[0], gpu_pts[-1]
        slope = (g1 - g0) / max(f1 - f0, 1)
        base = g0 - slope * f0
        print(f"[Wall 2 | GPU memory] base~{base:.0f} MiB + {slope:.2f} MiB/frame. "
              + (f"Extrapolated to hit 80GB (A800) at ~{int((80*1024 - base)/slope)} "
                 f"input frames." if slope > 0 else "GPU growth ~flat in this range."))
    elif any(r.get("status") == "oom_cuda" for r in records):
        first = next(r for r in records if r.get("status") == "oom_cuda")
        print(f"[Wall 2 | GPU memory] CUDA OOM at frame budget {first['budget_frames']}.")

    # Wall 0: host RAM (CachedVideoStream raw-frame cache).
    host_pts = [(r["budget_frames"], r["peak_host_rss_mib"]) for r in records if r.get("peak_host_rss_mib")]
    if len(host_pts) >= 2:
        (f0, h0), (f1, h1) = host_pts[0], host_pts[-1]
        slope = (h1 - h0) / max(f1 - f0, 1)
        print(f"[Wall 0 | host RAM] {slope:.2f} MiB/frame "
              f"(CachedVideoStream keeps every raw frame on CPU; "
              f"vipe/pipeline/default.py:113).")
    if any(r.get("status") == "oom_host" for r in records):
        first = next(r for r in records if r.get("status") == "oom_host")
        print(f"[Wall 0 | host RAM] host OOM (SIGKILL) at frame budget "
              f"{first['budget_frames']} -- the FIRST wall hit. Lower resolution "
              f"before feeding vipe, or split the video.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--child", help="(internal) run one trial; arg is JSON payload")
    p.add_argument("--manifest", default=DEFAULT_MANIFEST)
    p.add_argument("--video", help="skip manifest scan; sweep this video path")
    p.add_argument("--scan", type=int, default=60,
                   help="probe the first N manifest rows to pick the longest (default 60)")
    p.add_argument("--frames", help="comma list of frame budgets, e.g. 300,600,1200,2400")
    p.add_argument("--frame-start", type=int, default=0, dest="frame_start")
    p.add_argument("--frame-skip", type=int, default=1, dest="frame_skip")
    p.add_argument("--pipeline", default="default", help="vipe pipeline config (default|no_vda|...)")
    p.add_argument("--vipe-root", default=DEFAULT_VIPE_ROOT, dest="vipe_root")
    p.add_argument("--vipe-overrides", default="", dest="vipe_overrides",
                   help='JSON dict of pipeline.* overrides, e.g. \'{"slam.buffer": 2048}\'')
    p.add_argument("--chunk-size", type=int, default=0,
                   help="sampled frames per chunk for run_single (0=off)")
    p.add_argument("--overlap", type=int, default=81, help="inter-chunk overlap frames")
    p.add_argument("--clip-align", type=int, default=81, dest="clip_align",
                   help="chunk boundary alignment; must match fixed_clip.clip_len")
    p.add_argument("--chunk-sizes", default="",
                   help="comma list of chunk_size values to sweep at FULL length, e.g. 0,810,1620,3240")
    p.add_argument("--workers-per-gpu", type=int, default=1, dest="workers_per_gpu",
                   help="concurrent run_single workers on the same GPU (aggregate-peak sweet-spot test)")
    p.add_argument("--diagnose-scale", action="store_true", dest="diagnose_scale",
                   help="run each planned chunk independently and report inter-chunk Umeyama scale -> SE3/Sim3")
    p.add_argument("--gpu", type=int, default=0, help="CUDA device index (0 or 1 on the A800 box)")
    p.add_argument("--outdir", default=str(REPO_ROOT / "tests" / "vipe" / "_vipe_stress"))
    return p.parse_args()


def main():
    args = parse_args()

    if args.child is not None:
        _child_main(json.loads(args.child))
        return

    if args.diagnose_scale:
        Path(args.outdir).mkdir(parents=True, exist_ok=True)
        diagnose_scale(args, pick_video(args))
        return

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    meta = pick_video(args)
    ladder = build_ladder(args, meta)
    print(f"Frame ladder: {ladder}")
    (Path(args.outdir) / "video_meta.json").write_text(json.dumps(meta, indent=2))

    records: list[dict] = []
    for idx, budget in enumerate(ladder):
        rec = run_trial(args, meta, budget, idx)
        records.append(rec)
        # Stop climbing once we've hit a hard wall -- larger budgets only repeat it.
        if rec.get("status") in ("oom_cuda", "oom_host"):
            print(f"\nHit a memory wall at {budget} frames; stopping the sweep.")
            break

    (Path(args.outdir) / "summary.json").write_text(json.dumps(records, indent=2))
    diagnose(records)
    print(f"\nPer-trial JSON + summary.json in: {args.outdir}")


if __name__ == "__main__":
    main()


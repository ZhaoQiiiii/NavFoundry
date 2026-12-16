"""视频预处理中的基础质检，不调用大模型。

FFmpeg 检查完整解码，OpenCV 顺序计算清晰度、亮度、帧差和闪烁指标；
输出逐帧指标、PTS、异常区间以及供去重使用的抽帧 pHash。
文件不可读可以拒绝；暗、模糊、静止等只提示复核，阈值尚未做业务标定。
"""


import subprocess
import time


from pathlib import Path

import cv2

import numpy as np

from video2data.shared.storage.local import atomic_json, atomic_bytes, canonical


from video2data.shared.io.video import probe
from video2data.shared.utils.timing import timed, span, accumulated
DEFAULTS = dict(blur_variance=50, dark_ratio=.8, bright_ratio=.8,
                freeze_mae=.25, freeze_seconds=1.0, flicker_delta=15,
                time_gap_seconds=1.0, scene_threshold=27.0, max_seconds=10.0,
                phash_distance=8)


def time_boundaries(pts, gap):
    return [{"frame": i, "reason": "time_reset" if pts[i] <= pts[i-1] else "time_gap",
             "delta_seconds": pts[i]-pts[i-1]} for i in range(1, len(pts))
            if pts[i] <= pts[i-1] or pts[i]-pts[i-1] > gap]


def phash(gray):
    """把灰度图缩到 32×32，取 DCT 低频系数与中位数比较，生成感知指纹。
    丢掉直流分量，降低整体亮度对指纹的影响；结果供近重复候选比较。
    """
    small = cv2.resize(gray, (32, 32)).astype(np.float32)
    coeff = cv2.dct(small)[:8, :8].flatten()[1:]
    return format(sum(int(v > np.median(coeff)) << i for i, v in enumerate(coeff)), "016x")


def intervals(indices, pts):
    output = []
    for i in indices:
        if output and i == output[-1]["end_frame"] + 1:
            output[-1].update(end_frame=i, end_pts=pts[i])
        else:
            output.append(dict(start_frame=i, end_frame=i, start_pts=pts[i], end_pts=pts[i]))
    return output


@timed('quality.full_scan')
def quality(source, folder, config):
    """完整扫描视频：先核对解码/帧数，再计算画质指标与异常区间。
    Laplacian 方差衡量纹理清晰度；暗亮像素比例看曝光；帧差看静止；
    平均亮度跳变看闪烁。它们只是规则信号，不是“视频好不好”的最终答案。
    """
    folder.mkdir(parents=True, exist_ok=True)
    thresholds = DEFAULTS | config
    path = Path(source["path"])
    stream, pts = probe(path)
    with span('quality.ffmpeg_integrity_decode'):
        decoded = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-xerror", "-i", str(path),
            "-map", "0:v:0", "-f", "null", "-"], capture_output=True, timeout=180)
    metrics, hashes = [], []
    selected = set(np.linspace(0, len(pts)-1, min(16, len(pts)), dtype=int).tolist())
    cap = cv2.VideoCapture(str(path))
    previous = None
    costs = dict(decode=0., metrics=0., phash=0., poster=0.)
    try:
        while True:
            tick = time.perf_counter()
            ok, frame = cap.read()
            costs['decode'] += time.perf_counter()-tick
            if not ok:
                break
            index = len(metrics)
            tick = time.perf_counter()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (320, max(1, round(gray.shape[0]*320/gray.shape[1]))))
            mean = float(gray.mean())
            metrics.append(dict(frame=index, mean=mean,
                blur=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                dark=float(np.mean(gray < 20)), bright=float(np.mean(gray > 235)),
                mae=None if previous is None else float(np.abs(gray.astype(float)-previous).mean()),
                flicker=None if previous is None else abs(mean-float(previous.mean()))))
            costs['metrics'] += time.perf_counter()-tick
            tick = time.perf_counter()
            if index in selected:
                hashes.append(dict(frame=index, phash=phash(gray)))
            costs['phash'] += time.perf_counter()-tick
            tick = time.perf_counter()
            if index == 0:
                cv2.imwrite(str(folder / "poster.jpg"), frame)
            costs['poster'] += time.perf_counter()-tick
            previous = gray.astype(float)
    finally:
        cap.release()
        for name, seconds in costs.items():
            accumulated('quality.'+name, seconds, len(metrics))
    reasons = []
    if decoded.returncode or decoded.stderr.strip():
        reasons.append("continuous_decode_failed")
    if len(metrics) != len(pts):
        reasons.append("decoded_frame_count_mismatch")
    declared = stream.get("nb_frames")
    if declared and declared != "N/A" and int(declared) != len(pts):
        reasons.append("declared_frame_count_mismatch")
    boundaries = time_boundaries(pts, thresholds["time_gap_seconds"])
    anomaly = {}
    for name, predicate in {
        "blur": lambda r: r["blur"] < thresholds["blur_variance"],
        "dark": lambda r: r["dark"] > thresholds["dark_ratio"],
        "overexposure": lambda r: r["bright"] > thresholds["bright_ratio"],
        "freeze": lambda r: r["mae"] is not None and r["mae"] < thresholds["freeze_mae"],
        "flicker": lambda r: r["flicker"] is not None and r["flicker"] > thresholds["flicker_delta"],
    }.items():
        spans = intervals([r["frame"] for r in metrics if r["frame"] < len(pts) and predicate(r)], pts)
        if name == "freeze":
            spans = [r for r in spans if r["end_pts"]-r["start_pts"] >= thresholds["freeze_seconds"]]
        anomaly[name] = spans
    with span('quality.metrics_and_pts_write'):
        atomic_bytes(folder / "frame_metrics.jsonl", b"".join(canonical(r)+b"\n" for r in metrics))
        atomic_json(folder / "pts.json", pts)
    return dict(execution="succeeded", status="rejected" if reasons else
                "needs_review" if boundaries or any(anomaly.values()) else "passed",
                readable=not reasons, reasons=reasons, stream=stream, frame_count=len(pts),
                decoded_frames=len(metrics), pts=pts, hard_boundaries=boundaries,
                anomalies=anomaly, hashes=hashes, thresholds=thresholds,
                threshold_scope="uncalibrated_review_only", metric_resolution_width=320)


"""同一轨迹域内的相机相对运动标签。

相对变换定义为 `inv(T_start) @ T_end`，平移表达在起点相机坐标系，旋转导出为
旋转向量（rad）；时间差使用端点实际 PTS。只使用实际返回的位姿端点，不插值、
不外推。标签来源是估计相机运动，不是飞控动作；原生尺度不因写入标签而变成米制。
"""
import numpy as np
from scipy.spatial.transform import Rotation

SCHEMA_VERSION = "motion-labels-v1"


def _domain_rows(geometry):
    domains = []
    for domain in (geometry or {}).get("domains", []):
        if domain.get("status") != "accepted":
            continue
        rows = {row["source_frame_index"]: row for row in domain.get("rows", [])}
        if rows:
            domains.append((domain, rows))
    return domains


def _locate(domains, anchor, future):
    for domain, rows in domains:
        if anchor in rows and future in rows:
            return domain, rows[anchor], rows[future]
    anchored = any(anchor in rows for _, rows in domains)
    forwarded = any(future in rows for _, rows in domains)
    if anchored and forwarded:
        return "cross_domain_pair"
    return "future_pose_missing" if anchored else "anchor_pose_missing"


def build_motion_labels(geometry, endpoint_pairs):
    domains = _domain_rows(geometry)
    labels, skipped = [], []
    for pair in endpoint_pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            skipped.append({"anchor_frame_index": None, "future_frame_index": None,
                            "reason": "invalid_endpoint_pair"})
            continue
        anchor, future = int(pair[0]), int(pair[1])
        located = _locate(domains, anchor, future)
        if isinstance(located, str):
            skipped.append({"anchor_frame_index": anchor, "future_frame_index": future,
                            "reason": located})
            continue
        domain, start, end = located
        start_matrix = np.asarray(start["c2w"], dtype=float)
        end_matrix = np.asarray(end["c2w"], dtype=float)
        relative = np.linalg.inv(start_matrix) @ end_matrix
        delta_t = float(end["source_pts_seconds"]) - float(start["source_pts_seconds"])
        valid, reason = True, None
        if not np.isfinite(relative).all():
            valid, reason = False, "relative_transform_invalid"
        elif delta_t <= 0:
            valid, reason = False, "delta_t_not_positive"
        try:
            rotation = Rotation.from_matrix(relative[:3, :3]).as_rotvec()
        except ValueError:
            rotation = np.full(3, np.nan)
            valid, reason = False, "rotation_vector_invalid"
        labels.append({
            "anchor_frame_index": anchor,
            "future_frame_index": future,
            "anchor_pts_seconds": float(start["source_pts_seconds"]),
            "future_pts_seconds": float(end["source_pts_seconds"]),
            "delta_t": delta_t,
            "coordinate_frame_id": domain["coordinate_frame_id"],
            "scale_status": domain.get("scale_status", "unknown"),
            "scale_domain_id": domain.get("scale_domain_id"),
            "metric_ground_truth": bool(domain.get("metric_ground_truth", False)),
            "relative_transform": relative.tolist(),
            "translation_start_camera": relative[:3, 3].tolist(),
            "rotation_vector_rad": np.asarray(rotation, dtype=float).tolist(),
            "mask": {"translation": valid, "rotation": valid, "delta_t": delta_t > 0},
            "valid": valid,
            "reason": reason,
            "label_origin": "estimated_camera_motion",
        })
    valid_count = sum(label["valid"] for label in labels)
    return {
        "schema_version": SCHEMA_VERSION,
        "label_origin": "estimated_camera_motion",
        "camera_axes": (domains[0][0].get("camera_axes") if domains else "unknown"),
        "pose_format": (domains[0][0].get("pose_format") if domains else "c2w_4x4"),
        "labels": labels,
        "skipped": skipped,
        "counts": {"requested": len(endpoint_pairs), "valid": valid_count,
                   "invalid": len(labels) - valid_count, "skipped": len(skipped)},
        "missing": list((geometry or {}).get("missing") or []),
        "metric_ground_truth": bool(labels) and all(label["metric_ground_truth"] for label in labels),
        "action_ground_truth": False,
    }

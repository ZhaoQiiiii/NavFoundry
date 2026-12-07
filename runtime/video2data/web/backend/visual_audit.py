"""读取独立的视觉复看意见；不覆盖原模型输出，也不生成“人工通过”。

复看仅覆盖模型选出的子集。展示时重新按源哈希核对，源文件被替换或意见
重复时跳过对应意见，不能把旧视频的结论套在新视频上。
"""
from collections import Counter
from pathlib import Path
from video2data.common.storage.local import read_json

VERDICTS = ("confirmed_anomaly", "not_supported", "uncertain")


def load_visual_audit(root, source_rows):
    path = Path(root) / "visual_audit.json"
    if not path.is_file():
        return None, {}
    audit = read_json(path)
    if (audit.get("schema_version") != 1
            or audit.get("review_type") != "assistant_visual_review"
            or audit.get("human_confirmation") is not False):
        return {"error": "invalid_visual_audit", "count": 0}, {}
    sources = {row["sample_id"]: row for row in source_rows}
    entries = audit.get("rows", [])
    occurrences = Counter(row.get("sample_id") for row in entries)
    accepted, rejected = {}, []
    for row in entries:
        sid = row.get("sample_id")
        source = sources.get(sid)
        if (not source or occurrences[sid] != 1
                or row.get("source_sha256") != source.get("source_sha256")
                or source.get("status") != "abnormal"
                or row.get("verdict") not in VERDICTS
                or row.get("human_confirmation") is not False):
            rejected.append(sid)
            continue
        accepted[sid] = row
    counts = {name: sum(r["verdict"] == name for r in accepted.values()) for name in VERDICTS}
    total = len(accepted)
    decided = total - counts["uncertain"]
    # 两个分母都明示。未复看的负样本不参与，不能算全批准确率/召回率。
    summary = {key: value for key, value in audit.items() if key != "rows"}
    summary.update({"count": total, "counts": counts, "invalid_samples": rejected,
                    "flagged_count": sum(r.get("status") == "abnormal" for r in source_rows),
                    "confirmed_fraction": counts["confirmed_anomaly"] / total if total else None,
                    "decided_count": decided,
                    "precision_among_decided": counts["confirmed_anomaly"] / decided if decided else None,
                    "dataset_accuracy": None, "recall": None})
    return summary, accepted

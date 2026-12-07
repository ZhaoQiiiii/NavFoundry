#!/usr/bin/env python3
"""把 ROG/planner/command trace 关联成穿面因果时间轴。"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from crossing_trace import (  # noqa: E402
    command_attribution,
    commits_by_version,
    nearby_rows,
    query_class,
    read_jsonl,
)

SCHEMA = "zero-foundry/crossing-diagnosis.v1"
TIMELINE_FIELDS = [
    "crossing_index",
    "event",
    "stamp",
    "relative_to_crossing_s",
    "plan_id",
    "trajectory_version",
    "position",
    "type",
    "detail",
]


def _stamp(row, default=0.0):
    try:
        return float(row.get("stamp", default))
    except (TypeError, ValueError):
        return default


def _point(row):
    point = row.get("position")
    if isinstance(point, list) and len(point) == 3:
        return [float(value) for value in point]
    return None


def classify_crossing(crossing, planner_rows, commands, map_rows, radius=0.5):
    cross_stamp = float(crossing.get("stamp", 0.0))
    cross_point = [float(value) for value in crossing["point"]]
    commits = commits_by_version(planner_rows)
    command = min(commands, key=lambda row: abs(_stamp(row) - cross_stamp)) if commands else None
    attribution = (
        command_attribution(command, commits)
        if command is not None
        else {"status": "missing_command", "plan_id": None, "version": None, "commit": None}
    )
    plan_id = attribution.get("plan_id")
    near_queries = [
        row
        for row in planner_rows
        if row.get("kind") == "actual_map_query"
        and plan_id is not None
        and row.get("plan_id") == plan_id
        and _point(row) is not None
        and _stamp(row) <= cross_stamp + 0.2
        and all(abs(_point(row)[index] - cross_point[index]) <= radius for index in range(3))
    ]
    query_types = Counter(query_class(row) for row in near_queries)
    raw_unknown = sum(1 for row in near_queries if row.get("raw_type") == "UNKNOWN")
    inconsistent = [row for row in near_queries if row.get("inconsistent_snapshot")]
    near_map = [
        row
        for row in map_rows
        if row.get("kind") == "cell_transition"
        and _point(row) is not None
        and all(abs(_point(row)[index] - cross_point[index]) <= radius for index in range(3))
    ]
    hit_before = [
        row for row in near_map
        if _stamp(row) <= cross_stamp and row.get("to_type") == "OCCUPIED"
    ]
    hit_after = [
        row for row in near_map
        if _stamp(row) > cross_stamp and row.get("to_type") == "OCCUPIED"
    ]
    command_distance = None
    if command is not None and _point(command) is not None:
        command_distance = sum(
            (_point(command)[index] - cross_point[index]) ** 2 for index in range(3)
        ) ** 0.5

    if attribution.get("status") != "active_commit":
        classification = "uncommitted_command"
    elif command_distance is not None and command_distance > radius:
        classification = "execution_deviation"
    elif not near_queries:
        classification = "planner_queries_missing"
    elif inconsistent:
        classification = "concurrent_map_update"
    elif query_types.get("occupied") or query_types.get("out_of_map"):
        classification = "occupied_not_rejected"
    elif query_types.get("free") and raw_unknown:
        classification = "unknown_treated_as_free"
    elif query_types.get("unknown"):
        classification = "unknown_space_not_rejected"
    elif hit_before:
        classification = "map_hit_before_plan_not_rejected"
    elif hit_after:
        classification = "obstacle_after_crossing"
    else:
        classification = "no_map_anomaly_detected"

    return {
        "crossing_index": crossing.get("index"),
        "stamp": cross_stamp,
        "point": cross_point,
        "classification": classification,
        "command": {
            "stamp": None if command is None else _stamp(command),
            "position": None if command is None else _point(command),
            "distance_m": command_distance,
            "status": attribution.get("status"),
            "version": attribution.get("version"),
            "plan_id": plan_id,
        },
        "commit": attribution.get("commit"),
        "near_query_count": len(near_queries),
        "query_types": dict(query_types),
        "raw_unknown_count": raw_unknown,
        "map_hit_before_crossing": len(hit_before),
        "map_hit_after_crossing": len(hit_after),
        "near_queries": near_queries,
    }


def _timeline_rows(crossings, planner_rows, commands, map_rows, cloud_rows=None):
    rows = []
    for result in crossings:
        index = result["crossing_index"]
        cross_stamp = result["stamp"]
        command = result["command"]
        if command["stamp"] is not None:
            rows.append(
                {
                    "crossing_index": index,
                    "event": "command",
                    "stamp": command["stamp"],
                    "relative_to_crossing_s": command["stamp"] - cross_stamp,
                    "plan_id": command["plan_id"],
                    "trajectory_version": command["version"],
                    "position": command["position"],
                    "type": command["status"],
                    "detail": command["distance_m"],
                }
            )
        commit = result.get("commit") or {}
        if commit:
            rows.append(
                {
                    "crossing_index": index,
                    "event": "commit",
                    "stamp": commit.get("stamp"),
                    "relative_to_crossing_s": float(commit.get("stamp", 0.0)) - cross_stamp,
                    "plan_id": commit.get("plan_id"),
                    "trajectory_version": commit.get("trajectory_version"),
                    "position": "",
                    "type": "committed",
                    "detail": commit.get("duration_s"),
                }
            )
        for query in result["near_queries"]:
            rows.append(
                {
                    "crossing_index": index,
                    "event": "query",
                    "stamp": _stamp(query),
                    "relative_to_crossing_s": _stamp(query) - cross_stamp,
                    "plan_id": query.get("plan_id"),
                    "trajectory_version": "",
                    "position": _point(query),
                    "type": query_class(query),
                    "detail": f"raw={query.get('raw_type')} inf={query.get('inf_type')}",
                }
            )
        cloud_rows = cloud_rows or []
        received = {
            row.get("cloud_id"): row
            for row in cloud_rows
            if row.get("kind") == "cloud_received"
        }
        for cloud in cloud_rows:
            if cloud.get("kind") != "cloud_consumed":
                continue
            if abs(_stamp(cloud) - cross_stamp) > 1.5:
                continue
            header = received.get(cloud.get("cloud_id"), {})
            rows.append(
                {
                    "crossing_index": index,
                    "event": "cloud_consumed",
                    "stamp": _stamp(cloud),
                    "relative_to_crossing_s": _stamp(cloud) - cross_stamp,
                    "plan_id": "",
                    "trajectory_version": "",
                    "position": "",
                    "type": "consumed",
                    "detail": (
                        f"cloud_id={cloud.get('cloud_id')} "
                        f"header={header.get('header_stamp')} points={cloud.get('points')} "
                        f"pending={cloud.get('pending_before')}"
                    ),
                }
            )
    rows.sort(key=lambda row: (row["crossing_index"], row["stamp"] or 0.0))
    return rows


def _write_plot(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 4.5))
    colors = {
        "unknown_treated_as_free": "tab:red",
        "occupied_not_rejected": "tab:orange",
        "concurrent_map_update": "tab:purple",
        "planner_queries_missing": "tab:gray",
        "obstacle_after_crossing": "tab:blue",
        "map_hit_before_plan_not_rejected": "tab:brown",
        "execution_deviation": "tab:green",
        "uncommitted_command": "black",
        "unknown_space_not_rejected": "tab:pink",
        "no_map_anomaly_detected": "tab:cyan",
    }
    for result in results:
        axis.scatter(
            result["stamp"], 0, color=colors.get(result["classification"], "gray"),
            s=70, label=result["classification"],
        )
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axis.legend(unique.values(), unique.keys(), fontsize=7, loc="upper left")
    axis.set_yticks([])
    axis.set_xlabel("trace stamp (s)")
    axis.set_title("crossing classification timeline")
    axis.grid(True, axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def diagnose_case(case, trace_dir, output_dir, radius=0.5):
    case = dict(case)
    trace_dir = Path(trace_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    planner_rows = read_jsonl(trace_dir / "planner_probe.jsonl")
    commands = read_jsonl(trace_dir / "command_trace.jsonl")
    map_rows = read_jsonl(trace_dir / "map_probe.jsonl")
    cloud_rows = read_jsonl(trace_dir / "cloud_lineage.jsonl")
    crossings = [
        classify_crossing(item, planner_rows, commands, map_rows, radius=radius)
        for item in case.get("crossings") or []
    ]
    timeline = _timeline_rows(crossings, planner_rows, commands, map_rows, cloud_rows)
    with (output_dir / "causal_timeline.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TIMELINE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in timeline:
            writer.writerow(row)
    counts = Counter(item["classification"] for item in crossings)
    primary = counts.most_common(1)[0][0] if counts else "planner_queries_missing"
    diagnosis = {
        "schema": SCHEMA,
        "case_id": case.get("case_id", ""),
        "trace_dir": str(trace_dir),
        "reference_credibility": (case.get("reference") or {}).get("credibility"),
        "crossing_count": len(crossings),
        "class_counts": dict(counts),
        "primary_hypothesis": primary,
        "crossings": [
            {key: value for key, value in item.items() if key != "near_queries"}
            for item in crossings
        ],
        "limitations": [
            "分类依赖 trace 记录完整性；缺记录或 map version 不一致时不能下根因结论。",
            "raw/inf 查询是只读探针；它们不改变规划分支。",
            "open reference mesh 不提供独立真实障碍真值。",
        ],
    }
    (output_dir / "diagnosis.json").write_text(
        json.dumps(diagnosis, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_plot(crossings, output_dir / "crossing_timeline.png")
    return diagnosis


def main():
    parser = argparse.ArgumentParser(description="关联穿面 trace 并输出诊断")
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--trace-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--radius", type=float, default=0.5)
    args = parser.parse_args()
    case = json.loads((Path(args.case_dir) / "case.json").read_text(encoding="utf-8"))
    result = diagnose_case(case, args.trace_dir, args.output_dir, radius=args.radius)
    print(f"[analyze_crossing_trace] {result['primary_hypothesis']} {result['class_counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

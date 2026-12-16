"""Export measured Run timings to JSON + CSV, without legacy exports or secrets."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "pipelines"))
from video2data.core.orch.run_state import load_run_rows, load_run_state
from video2data.core.shared.storage.local import read_json
from video2data.core.shared.utils.timing import report as timing_report


def stage_timings(history, records):
    stages = []
    for entry in history:
        if not isinstance(entry, dict):
            continue
        name = entry.get("stage")
        if not isinstance(name, str):
            continue
        measured = [row for row in records
                    if row.get("kind") == "stage"
                    and ((row.get("labels") or {}).get("name")
                         or (row.get("labels") or {}).get("name_key")) == name]
        stages.append({
            "stage": name,
            "execution": entry.get("execution"),
            "run_id": entry.get("run_id"),
            "wall_seconds": (sum(row["seconds"] for row in measured)
                             if measured else None),
        })
    return stages


def substep_rows(records):
    by_id = {row["id"]: row for row in records}
    sums = {}
    for row in records:
        stage = sample = None
        parent = row
        while parent:
            labels = parent.get("labels") or {}
            if parent.get("kind") == "stage":
                stage = labels.get("name") or labels.get("name_key")
            if parent.get("kind") == "sample":
                sample = labels.get("sample_id")
            parent = by_id.get(parent.get("parent_id"))
        key = (stage or "framework", sample or "batch", row["name"])
        result = sums.setdefault(key, {"calls": 0, "inclusive_seconds": 0.,
                                       "exclusive_seconds": 0.})
        result["calls"] += 1
        result["inclusive_seconds"] += row["seconds"]
        result["exclusive_seconds"] += row["self_seconds"]
    return sorted(sums.items())


def export(root, run_id, output):
    root = Path(root)
    run = root / "runs" / str(run_id)
    if not run.is_dir():
        raise ValueError("run_not_found")
    output = Path(output)
    if output.exists():
        raise ValueError("output_already_exists")
    timing_path = run / "timing/spans.jsonl"
    timing = timing_report(timing_path)
    records = timing.get("records", []) if timing.get("available") else []
    available = bool(timing.get("available") and records)
    reason = None if available else (
        timing.get("reason") or "no_timing_spans_recorded")
    state = load_run_state(run)
    rows = load_run_rows(run)
    config = read_json(run / "config.json") if (run / "config.json").is_file() else {}
    history_path = run / "stage_history.json"
    history = read_json(history_path) if history_path.is_file() else []
    if not isinstance(history, list):
        history = []
    data = {
        "run_id": str(run_id),
        "namespace": config.get("namespace"),
        "execution": state.get("execution"),
        "failed_stage": state.get("failed_stage"),
        "error_code": state.get("error_code"),
        "sample_count": len(rows),
        "available": available,
        "reason": reason,
        "clock": timing.get("clock") if available else None,
        "total_wall_seconds": (timing.get("total_wall_seconds")
                               if available else None),
        "attempt_count": timing.get("attempt_count") if available else None,
        "incomplete_spans": timing.get("incomplete_spans") if available else None,
        "stages": stage_timings(history, records),
        "detailed_timing": timing,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "benchmark.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2))
    with (output / "substeps.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["stage", "sample_id", "operation", "calls",
                         "inclusive_seconds", "exclusive_seconds"])
        for (stage, sample, operation), values in substep_rows(records):
            writer.writerow([stage, sample, operation, values["calls"],
                             round(values["inclusive_seconds"], 6),
                             round(values["exclusive_seconds"], 6)])
    return {"output": str(output), "available": available, "reason": reason,
            "samples": len(rows), "spans": len(records)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.root, args.run_id, args.output),
                     ensure_ascii=False))

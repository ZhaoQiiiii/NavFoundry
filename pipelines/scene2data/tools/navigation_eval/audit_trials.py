#!/usr/bin/env python3
"""只读审计导航实验的 trial 身份、组级归档与输入摘要。

trial 身份是 (candidate, repeat_id, group_id, target_index, cycle, run_id)；
repeat_id 来自 experiment/group_results/collection 的 attempt_id，不按
run_id 时间戳猜测。缺失事件保留 missing_data，不因 collection complete
补推为 reached。
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from record_run import classify_run, read_events, read_json  # noqa: E402

SCHEMA = "zero-foundry/navigation-audit.v1"
REPEAT_PATTERN = re.compile(r"(?:^|_)(r\d+)(?:_|$)", re.IGNORECASE)
GROUP_PATTERN = re.compile(r"_g(\d+)(?:_|$)")
CYCLE_PATTERN = re.compile(r"_c(\d+)(?:_|$)")

TRIAL_FIELDS = [
    "candidate",
    "experiment",
    "repeat_id",
    "group_id",
    "target_index",
    "target_index_source",
    "cycle",
    "run_id",
    "run_dir",
    "observed",
    "event_result",
    "event_result_raw",
    "goal_was_adjusted",
    "reached_event",
    "requested_x",
    "requested_y",
    "requested_z",
    "adjusted_x",
    "adjusted_y",
    "adjusted_z",
    "collection_exit_code",
    "collection_status",
    "archive_status",
    "archive_reason",
    "status_conflict",
    "notes",
]

GROUP_FIELDS = [
    "candidate",
    "experiment",
    "repeat_id",
    "group_id",
    "archive_status",
    "archive_reason",
    "frozen_trial_count",
    "observed_trial_count",
    "collection_statuses",
    "event_results",
    "event_reached_count",
    "event_timeout_count",
    "event_missing_count",
    "status_conflict",
    "run_ids",
    "notes",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repeat_sort_key(repeat_id):
    match = re.fullmatch(r"r(\d+)", str(repeat_id or ""), re.IGNORECASE)
    if match:
        return (0, int(match.group(1)), "")
    return (1, 0, str(repeat_id or ""))


def group_sort_key(group_id):
    value = str(group_id or "")
    return (0, int(value), "") if value.isdigit() else (1, 0, value)


def repeat_from_text(value):
    match = REPEAT_PATTERN.search(str(value or ""))
    return match.group(1).lower() if match else ""


def infer_repeat_id(collection, run_dir, group_result=None):
    for value in (
        collection.get("attempt_id"),
        collection.get("repeat_id"),
        collection.get("repeat"),
        (group_result or {}).get("attempt_id"),
        (group_result or {}).get("repeat_id"),
        Path(run_dir).name,
    ):
        repeat_id = repeat_from_text(value)
        if repeat_id:
            return repeat_id
    return ""


def infer_group_id(collection, run_dir):
    value = str(collection.get("group_id") or "").strip()
    if value:
        return value
    match = GROUP_PATTERN.search(Path(run_dir).name)
    return match.group(1) if match else ""


def infer_cycle(collection, run_dir):
    value = collection.get("cycle")
    try:
        return int(value)
    except (TypeError, ValueError):
        match = CYCLE_PATTERN.search(Path(run_dir).name)
        return int(match.group(1)) if match else 0


def discover_candidates(experiment_dir):
    root = Path(experiment_dir)
    if (root / "runs").is_dir() or (root / "plan.json").is_file():
        return [("experiment", root)]
    return [
        (path.name, path)
        for path in sorted(root.iterdir())
        if path.is_dir() and ((path / "runs").is_dir() or (path / "plan.json").is_file())
    ]


def load_plan(candidate_dir):
    for relative in ("plan.json", "plan/plan.json", "plan_frozen/plan.json"):
        path = Path(candidate_dir) / relative
        if path.is_file():
            return read_json(path), path
    return None, None


def plan_groups(plan):
    groups = {}
    if not plan:
        return groups
    for group in plan.get("groups") or []:
        group_id = str(group.get("group_id") or "")
        if not group_id:
            continue
        targets = [index for index in range(1, int(group.get("targets_in_group") or 0) + 1)]
        groups[group_id] = targets
    return groups


def load_group_results(candidate_dir):
    directory = Path(candidate_dir) / "group_results"
    entries = []
    if not directory.is_dir():
        return entries
    for path in sorted(directory.glob("*.json")):
        payload = read_json(path, {}) or {}
        repeat_id = infer_repeat_id(payload, path, payload)
        group_id = str(payload.get("group_id") or "")
        entries.append(
            {
                "path": path,
                "payload": payload,
                "repeat_id": repeat_id,
                "group_id": group_id,
            }
        )
    return entries


def select_group_result(group_results, repeat_id, group_id):
    matches = [
        entry
        for entry in group_results
        if entry["repeat_id"] == repeat_id and entry["group_id"] == str(group_id)
    ]
    if not matches:
        return None
    return matches[-1]["payload"]


def expected_repeats(experiment, observed_repeats):
    repeats = experiment.get("repeats")
    try:
        count = int(repeats)
    except (TypeError, ValueError):
        count = 0
    if count > 0:
        return [f"r{index}" for index in range(1, count + 1)]
    return sorted(observed_repeats, key=repeat_sort_key)


def manifest_entry(path, kind):
    path = Path(path)
    if not path.is_file():
        return None
    return {
        "kind": kind,
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def add_manifest(entries, path, kind):
    entry = manifest_entry(path, kind)
    if entry is not None:
        entries.append(entry)


def run_rows(candidate_name, candidate_dir, plan_groups_by_id, group_results):
    runs_dir = Path(candidate_dir) / "runs"
    rows = []
    observed_repeats = set()
    observed_groups = set()
    group_failures = {}
    if not runs_dir.is_dir():
        return rows, observed_repeats, observed_groups, group_failures
    for run_dir in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
        classified = classify_run(run_dir)
        collection = classified["collection"] or {}
        repeat_id = infer_repeat_id(collection, run_dir)
        group_id = infer_group_id(collection, run_dir)
        cycle = infer_cycle(collection, run_dir)
        if repeat_id:
            observed_repeats.add(repeat_id)
        if group_id:
            observed_groups.add(group_id)
        archive = select_group_result(group_results, repeat_id, group_id) or {}
        expected_targets = plan_groups_by_id.get(group_id) or []
        for attempt in classified["attempts"]:
            target_index = attempt.get("target_index")
            target_source = "event"
            if target_index is None and len(expected_targets) == 1:
                target_index = expected_targets[0]
                target_source = "frozen_single_target"
            elif target_index is None:
                target_source = "unknown"
            event_result_raw = attempt.get("event_result") or attempt["result"]
            notes = []
            if attempt.get("adjusted_flag"):
                notes.append("adjusted goal")
            if classified["missing_odom"]:
                notes.append("missing odom")
            if target_source == "frozen_single_target":
                notes.append("target inferred from single-target group")
            rows.append(
                {
                    "candidate": candidate_name,
                    "experiment": "",
                    "repeat_id": repeat_id,
                    "group_id": group_id,
                    "target_index": "" if target_index is None else target_index,
                    "target_index_source": target_source,
                    "cycle": cycle,
                    "run_id": classified["run_id"],
                    "run_dir": str(run_dir),
                    "observed": True,
                    "event_result": attempt["result"],
                    "event_result_raw": event_result_raw,
                    "goal_was_adjusted": bool(attempt.get("adjusted_flag")),
                    "reached_event": bool(attempt.get("reached_event")),
                    "requested_x": (attempt.get("requested") or {}).get("x", ""),
                    "requested_y": (attempt.get("requested") or {}).get("y", ""),
                    "requested_z": (attempt.get("requested") or {}).get("z", ""),
                    "adjusted_x": (attempt.get("adjusted") or {}).get("x", ""),
                    "adjusted_y": (attempt.get("adjusted") or {}).get("y", ""),
                    "adjusted_z": (attempt.get("adjusted") or {}).get("z", ""),
                    "collection_exit_code": collection.get("exit_code", ""),
                    "collection_status": collection.get("status", ""),
                    "archive_status": archive.get("status", ""),
                    "archive_reason": archive.get("reason", ""),
                    "status_conflict": "",
                    "notes": "; ".join(notes),
                }
            )
            if target_index is None and attempt["result"] in (
                "timeout",
                "renderer_failed",
                "planner_crash",
                "interrupted",
                "collection_failed",
                "plan_failed",
            ):
                group_failures[(repeat_id, group_id)] = attempt["result"]
    return rows, observed_repeats, observed_groups, group_failures


def add_missing_rows(rows, candidate_name, experiment_id, repeats, plan_groups_by_id, group_failures):
    observed = {
        (row["repeat_id"], row["group_id"], str(row["target_index"]))
        for row in rows
        if str(row["target_index"])
    }
    for repeat_id in repeats:
        for group_id, targets in plan_groups_by_id.items():
            for target_index in targets:
                if (repeat_id, group_id, str(target_index)) in observed:
                    continue
                failure = group_failures.get((repeat_id, group_id))
                notes = "no run for frozen task"
                result = "missing_data"
                if failure:
                    result = failure
                    notes = f"group failed before first goal: {failure}"
                rows.append(
                    {
                        "candidate": candidate_name,
                        "experiment": experiment_id,
                        "repeat_id": repeat_id,
                        "group_id": group_id,
                        "target_index": target_index,
                        "target_index_source": "frozen",
                        "cycle": "",
                        "run_id": "",
                        "run_dir": "",
                        "observed": False,
                        "event_result": result,
                        "event_result_raw": "",
                        "goal_was_adjusted": False,
                        "reached_event": False,
                        "requested_x": "",
                        "requested_y": "",
                        "requested_z": "",
                        "adjusted_x": "",
                        "adjusted_y": "",
                        "adjusted_z": "",
                        "collection_exit_code": "",
                        "collection_status": "not_evaluated",
                        "archive_status": "",
                        "archive_reason": "",
                        "status_conflict": "",
                        "notes": notes,
                    }
                )


def mark_conflicts(rows):
    by_group = {}
    for row in rows:
        by_group.setdefault((row["repeat_id"], row["group_id"]), []).append(row)
    for group_rows in by_group.values():
        if not group_rows:
            continue
        archive_status = group_rows[0]["archive_status"]
        reached = any(row["event_result"] in ("reached_requested", "reached_adjusted") for row in group_rows)
        conflict = bool(reached and archive_status and archive_status != "complete")
        if conflict:
            for row in group_rows:
                row["status_conflict"] = True
                if "reached but archive" not in row["notes"]:
                    row["notes"] = "; ".join(filter(None, [row["notes"], f"reached but archive {archive_status}"]))


def summarize_groups(candidate_name, experiment_id, rows, repeats, plan_groups_by_id, group_results):
    observed = {(row["repeat_id"], row["group_id"]) for row in rows if row["group_id"]}
    expected = {
        (repeat_id, group_id)
        for repeat_id in repeats
        for group_id in plan_groups_by_id
    }
    keys = sorted(expected | observed, key=lambda item: (repeat_sort_key(item[0]), group_sort_key(item[1])))
    groups = []
    for repeat_id, group_id in keys:
        group_rows = [
            row for row in rows if row["repeat_id"] == repeat_id and row["group_id"] == group_id
        ]
        archive = select_group_result(group_results, repeat_id, group_id) or {}
        archive_status = archive.get("status") or "missing"
        archive_reason = archive.get("reason") or ""
        reached_count = sum(
            1 for row in group_rows if row["event_result"] in ("reached_requested", "reached_adjusted")
        )
        timeout_count = sum(1 for row in group_rows if row["event_result"] == "timeout")
        missing_count = sum(1 for row in group_rows if row["event_result"] == "missing_data")
        conflict = bool(reached_count and archive_status != "complete")
        notes = []
        if archive_status == "missing":
            notes.append("no group result")
        if conflict:
            notes.append("navigation reached but group archive not complete")
        groups.append(
            {
                "candidate": candidate_name,
                "experiment": experiment_id,
                "repeat_id": repeat_id,
                "group_id": group_id,
                "archive_status": archive_status,
                "archive_reason": archive_reason,
                "frozen_trial_count": len(plan_groups_by_id.get(group_id) or []),
                "observed_trial_count": len([row for row in group_rows if row["observed"]]),
                "collection_statuses": json.dumps(
                    dict(Counter(row["collection_status"] for row in group_rows if row["observed"])),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "event_results": json.dumps(
                    dict(Counter(row["event_result"] for row in group_rows)),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "event_reached_count": reached_count,
                "event_timeout_count": timeout_count,
                "event_missing_count": missing_count,
                "status_conflict": conflict,
                "run_ids": ";".join(sorted({row["run_id"] for row in group_rows if row["run_id"]})),
                "notes": "; ".join(notes),
            }
        )
    return groups


def audit_experiment(experiment_dir, output_dir):
    experiment_dir = Path(experiment_dir)
    experiment = read_json(experiment_dir / "experiment.json", {}) or {}
    experiment_id = experiment.get("experiment_id") or experiment_dir.name
    files = []
    add_manifest(files, experiment_dir / "experiment.json", "experiment")
    add_manifest(files, experiment_dir / "runs.jsonl", "runs_index")

    all_rows = []
    all_groups = []
    observed_repeats = set()
    candidate_manifests = {}
    for candidate_name, candidate_dir in discover_candidates(experiment_dir):
        plan, plan_path = load_plan(candidate_dir)
        groups_by_id = plan_groups(plan)
        group_results = load_group_results(candidate_dir)
        add_manifest(files, plan_path, "plan")
        for entry in group_results:
            add_manifest(files, entry["path"], "group_result")

        rows, repeats, observed_groups, group_failures = run_rows(
            candidate_name, candidate_dir, groups_by_id, group_results
        )
        observed_repeats.update(repeats)
        for row in rows:
            row["experiment"] = experiment_id
            add_manifest(files, Path(row["run_dir"]) / "collection.json", "collection")
            add_manifest(files, Path(row["run_dir"]) / "events.jsonl", "events")
            add_manifest(files, Path(row["run_dir"]) / "run.json", "run_metadata")
            add_manifest(files, Path(row["run_dir"]) / "odom.csv", "odom")
        candidate_manifests[candidate_name] = {
            "dir": str(candidate_dir),
            "plan": str(plan_path) if plan_path else None,
            "plan_sha256": sha256_file(plan_path) if plan_path else None,
            "groups": sorted(groups_by_id),
            "observed_groups": sorted(observed_groups, key=group_sort_key),
        }
        # 组失败只对缺失的 frozen target 生效；已有事件行保留原始事件分类。
        repeats_for_candidate = expected_repeats(experiment, repeats)
        add_missing_rows(
            rows,
            candidate_name,
            experiment_id,
            repeats_for_candidate,
            groups_by_id,
            group_failures,
        )
        mark_conflicts(rows)
        all_rows.extend(rows)

        all_groups.extend(
            summarize_groups(
                candidate_name,
                experiment_id,
                rows,
                repeats_for_candidate,
                groups_by_id,
                group_results,
            )
        )

    seen = set()
    unique_files = []
    for entry in files:
        if entry["path"] in seen:
            continue
        seen.add(entry["path"])
        unique_files.append(entry)
    unique_files.sort(key=lambda entry: entry["path"])

    all_rows.sort(
        key=lambda row: (
            repeat_sort_key(row["repeat_id"]),
            row["candidate"],
            group_sort_key(row["group_id"]),
            str(row["target_index"]),
            str(row["cycle"]),
            row["run_id"],
        )
    )
    all_groups.sort(
        key=lambda row: (
            repeat_sort_key(row["repeat_id"]),
            row["candidate"],
            group_sort_key(row["group_id"]),
        )
    )
    manifest = {
        "schema": SCHEMA,
        "experiment_dir": str(experiment_dir),
        "experiment_id": experiment_id,
        "experiment_sha256": sha256_file(experiment_dir / "experiment.json")
        if (experiment_dir / "experiment.json").is_file()
        else None,
        "candidates": candidate_manifests,
        "repeats": sorted(observed_repeats, key=repeat_sort_key),
        "files": unique_files,
        "trial_count": len(all_rows),
        "group_count": len(all_groups),
    }
    result = {"trials": all_rows, "groups": all_groups, "manifest": manifest}
    write_outputs(result, output_dir)
    return result


def csv_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return value


def write_outputs(result, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, fields, rows in (
        ("trial_index.csv", TRIAL_FIELDS, result["trials"]),
        ("group_reconciliation.csv", GROUP_FIELDS, result["groups"]),
    ):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({field: csv_value(row.get(field, "")) for field in fields})
    (output_dir / "input_manifest.json").write_text(
        json.dumps(result["manifest"], indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="导航实验 trial/组级只读审计")
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = audit_experiment(args.experiment_dir, args.output_dir)
    print(
        f"[audit_trials] trials={len(result['trials'])} groups={len(result['groups'])} "
        f"inputs={len(result['manifest']['files'])}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

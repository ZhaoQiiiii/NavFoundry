"""Per-source reports, evidence and source.json for sequence packages.

The root reports own only the all-input summary and cross-source duplicates;
each ``video_<sha>/`` owns its own summary, stage reports and evidence. A
source without sequences still receives reports.
"""

from pathlib import Path

from video2data.core.shared.storage.local import atomic_json
from video2data.core.shared.contracts.sequence_bundle import (
    source_directory,
)
from video2data.core.export.reports.report_common import (
    REPORTS_SCHEMA_VERSION,
    copy_evidence,
    stage_report,
)
from video2data.core.export.reports.managed_reports import (
    STAGE_ORDER,
    sequence_geometry_report,
    sequence_sampling_report,
    sequence_summary,
)

SOURCE_SCHEMA = "zero-foundry/sequence-source"
DUPLICATES_SCHEMA = "zero-foundry/sequence-duplicates"


def duplicate_groups(reports_snapshot):
    raw = reports_snapshot.get("duplicates")
    if raw is None:
        stage = (reports_snapshot.get("stages") or {}).get("duplicates") or {}
        raw = stage.get("groups")
    return normalize_duplicate_groups(
        raw, list(reports_snapshot.get("inputs") or []))


def groups_from_pairs(pairs, inputs):
    by_sample = {}
    for entry in inputs:
        sample_id = entry.get("sample_id")
        sha = (entry.get("source") or {}).get("sha256")
        if isinstance(sample_id, str) and isinstance(sha, str):
            by_sample[sample_id] = sha
    parent = {}

    def find(value):
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    resolved = []
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        left = by_sample.get(pair.get("left"))
        right = by_sample.get(pair.get("right"))
        if left is None or right is None or left == right:
            continue
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left
        resolved.append({
            "left": left, "right": right,
            "type": pair.get("type"),
            "median_hamming": pair.get("median_hamming"),
        })
    groups = {}
    for sha in list(parent):
        groups.setdefault(find(sha), set()).add(sha)
    rows = []
    for members in groups.values():
        if len(members) < 2:
            continue
        rows.append({
            "video_ids": sorted(members),
            "pairs": [pair for pair in resolved
                      if pair["left"] in members
                      and pair["right"] in members],
        })
    return sorted(rows, key=lambda row: row["video_ids"])


def normalize_duplicate_groups(raw, inputs):
    if not raw:
        return []
    if isinstance(raw, dict):
        if "video_ids" in raw:
            return [raw]
        if isinstance(raw.get("pairs"), list):
            return groups_from_pairs(raw["pairs"], inputs)
        if isinstance(raw.get("groups"), list):
            return normalize_duplicate_groups(raw["groups"], inputs)
        return []
    if not isinstance(raw, list):
        return []
    if all(isinstance(item, dict) and "video_ids" in item for item in raw):
        return [dict(item) for item in raw]
    return groups_from_pairs(raw, inputs)


def group_members(group):
    if not isinstance(group, dict):
        return []
    explicit = group.get("video_ids")
    if isinstance(explicit, list):
        return [value for value in explicit if isinstance(value, str)]
    members = []
    for value in group.values():
        if isinstance(value, str) and len(value) == 64:
            members.append(value)
        elif isinstance(value, list):
            members.extend(item for item in value if isinstance(item, str))
    return members


def source_duplicates(groups, video_id):
    local = []
    for group in groups:
        members = group_members(group)
        if video_id in members:
            local.append({"peers": [item for item in members
                                    if item != video_id],
                          "root": "reports/duplicates.json"})
    return local


def source_status(entries):
    statuses = [entry.get("status") or "unknown" for entry in entries]
    for status in ("failed", "blocked", "rejected", "needs_review",
                   "succeeded"):
        if status in statuses:
            return status
    return statuses[0] if statuses else "unknown"


def build_source_report_snapshots(reports_snapshot, sources):
    """Return one scoped view per source SHA; unknown evidence is rejected."""
    inputs = list(reports_snapshot.get("inputs") or [])
    evidence = list(reports_snapshot.get("evidence") or [])
    source_ids = {row["video_id"] for row in sources}
    for item in evidence:
        if item.get("video_id") not in source_ids:
            raise ValueError("unknown_source_evidence: %s"
                             % item.get("video_id"))
    groups = duplicate_groups(reports_snapshot)
    source_stages = reports_snapshot.get("source_stages") or {}
    source_rejections = reports_snapshot.get("source_rejections") or {}
    snapshots = {}
    for source in sources:
        video_id = source["video_id"]
        input_ids = set(source.get("input_ids") or [])
        entries = [entry for entry in inputs
                   if (entry.get("source") or {}).get("sha256") == video_id]
        if not entries and input_ids:
            entries = [entry for entry in inputs
                       if entry.get("sample_id") in input_ids]
        stages = {name: dict(value)
                  for name, value in (source_stages.get(video_id) or {}).items()}
        if not stages:
            for entry in entries:
                for name, value in (entry.get("stages") or {}).items():
                    stages.setdefault(name, dict(value))
        reasons = list(source_rejections.get(video_id) or [])
        if not reasons:
            for entry in entries:
                reasons.extend(entry.get("reasons") or [])
        metrics = dict(entries[0].get("metrics") or {}) if entries else {}
        source_meta = (entries[0].get("source") or {}) if entries else {}
        origin_name = source_meta.get("origin_name")
        if not origin_name:
            aliases = source.get("aliases") or []
            origin_name = Path(aliases[0]).name if aliases else None
        source_type = source_meta.get("source_kind")
        if source_type not in {"real", "generated", "unknown"}:
            source_type = source_meta.get("kind")
        snapshots[video_id] = {
            "video_id": video_id,
            "aliases": list(source.get("aliases") or []),
            "origin_name": origin_name,
            "source_type": (source_type if source_type in {
                "real", "generated", "unknown"} else "unknown"),
            "source_metadata": source_meta.get("source_metadata"),
            "sidecars": [
                {"role": item.get("role"),
                 "sha256": item.get("sha256"),
                 "origin_name": Path(str(item.get("path", ""))).name}
                for item in source_meta.get("sidecars") or []
                if isinstance(item, dict)],
            "status": source_status(entries),
            "reasons": reasons,
            "rejections": reasons,
            "stages": stages,
            "metrics": metrics,
            "pts_range": metrics.get("pts_range"),
            "elapsed_seconds": None,
            "elapsed_seconds_reason": "not_available_for_source",
            "duplicates": source_duplicates(groups, video_id),
            "evidence": [item for item in evidence
                         if item.get("video_id") == video_id],
            "inputs": entries,
        }
    return snapshots


def local_index(sequence_index, source, rows):
    sequence_rows = [row for row in sequence_index.get("sequences") or []
                     if row["video_id"] == source["video_id"]]
    known = {row["path"]: row for row in sequence_index.get("files") or []}
    files = [known[path] for row in sequence_rows
             for path in row["files"].values() if path in known]
    return {
        "schema_version": sequence_index.get("schema_version"),
        "dataset_id": sequence_index.get("dataset_id"),
        "export_rules_version": sequence_index.get("export_rules_version"),
        "sources": [source],
        "sequences": sequence_rows,
        "counts": {
            "inputs": len(source.get("aliases") or []),
            "videos": 1,
            "sequences": len(sequence_rows),
            "frames": sum(row["frames"] for row in sequence_rows),
        },
        "files": files,
    }


def write_source_reports(staging_root, reports_snapshot, sequence_index,
                         policy):
    """Write root summary/duplicates and per-source reports and evidence."""
    staging_root = Path(staging_root)
    source_views = build_source_report_snapshots(
        reports_snapshot, list(sequence_index.get("sources") or []))
    dataset_id = (sequence_index.get("dataset_id")
                  or (policy or {}).get("dataset_id"))
    groups = duplicate_groups(reports_snapshot)

    root_reports = {
        "summary": "reports/summary.json",
        "duplicates": "reports/duplicates.json",
    }
    reports_root = staging_root / "reports"
    reports_root.mkdir(parents=True, exist_ok=True)
    atomic_json(reports_root / "summary.json",
                sequence_summary(reports_snapshot, sequence_index, [],
                                 dataset_id))
    atomic_json(reports_root / "duplicates.json",
                {"schema": DUPLICATES_SCHEMA,
                 "execution": "succeeded" if groups else "not_executed",
                 "reason": None if groups else "duplicates_removed",
                 "groups": groups})

    source_results, evidence_rows = {}, []
    for source in sequence_index.get("sources") or []:
        video_id = source["video_id"]
        view = source_views[video_id]
        directory = source_directory(video_id)
        source_root = staging_root / directory
        source_reports = source_root / "reports"
        (source_reports / "stages").mkdir(parents=True, exist_ok=True)
        local_evidence = copy_evidence(
            staging_root, {"evidence": view["evidence"]},
            prefix=directory + "/reports/evidence")
        evidence_rows.extend(local_evidence)

        local_rows = [row for row in sequence_index.get("sequences") or []
                      if row["video_id"] == video_id]
        scoped_index = local_index(sequence_index, source, local_rows)
        input_ids = {entry.get("sample_id") for entry in view["inputs"]}
        rejections = {
            "sequence_rejections": [
                row for row in reports_snapshot.get("sequence_rejections") or []
                if row.get("video_id") == video_id],
            "geometry_rejections": [
                row for row in reports_snapshot.get("geometry_rejections") or []
                if row.get("video_id") == video_id
                or row.get("sample_id") in input_ids],
            "segment_rejections": [
                row for row in reports_snapshot.get("segment_rejections") or []
                if row.get("sample_id") in input_ids],
        }
        local_stages = {}
        batch_stages = reports_snapshot.get("stages") or {}
        for name in STAGE_ORDER:
            local = view["stages"].get(name)
            if local is None:
                local_stages[name] = {
                    "execution": "not_executed",
                    "reason": "stage_not_in_run_snapshot"}
                continue
            metrics = {"inputs": len(input_ids), "succeeded": 0,
                       "failed": 0, "blocked": 0}
            for entry in view["inputs"]:
                stage = (entry.get("stages") or {}).get(name) or {}
                execution = (stage.get("execution")
                             if isinstance(stage, dict) else stage)
                if execution in metrics:
                    metrics[execution] += 1
            merged = {
                "execution": local.get("execution", "not_executed"),
                "reason": local.get("reason"),
                "thresholds": (batch_stages.get(name) or {}).get("thresholds"),
                "metrics": metrics,
            }
            results = (batch_stages.get(name) or {}).get("results")
            if isinstance(results, list):
                merged["results"] = [
                    row for row in results
                    if isinstance(row, dict)
                    and row.get("sample_id") in input_ids]
            local_stages[name] = merged
        stage_snapshot = {"inputs": view["inputs"],
                          "stages": local_stages,
                          "duplicates": view["duplicates"],
                          **rejections}
        stage_paths = []
        for name in STAGE_ORDER:
            payload = stage_report(name, stage_snapshot, local_evidence)
            relative = "%s/reports/stages/%s.json" % (directory, name)
            atomic_json(source_reports / "stages" / (name + ".json"), payload)
            stage_paths.append(relative)

        geometry = sequence_geometry_report(scoped_index, rejections)
        geometry_path = "%s/reports/stages/geometry.json" % directory
        atomic_json(source_reports / "stages" / "geometry.json", geometry)
        stage_paths.append(geometry_path)
        sampling = sequence_sampling_report(scoped_index)
        sampling_path = "%s/reports/stages/sampling.json" % directory
        atomic_json(source_reports / "stages" / "sampling.json", sampling)
        stage_paths.append(sampling_path)

        summary = sequence_summary(stage_snapshot, scoped_index,
                                   local_evidence, dataset_id)
        atomic_json(source_reports / "summary.json", summary)

        source_payload = {
            "schema": SOURCE_SCHEMA,
            "video_id": video_id,
            "origin_name": view["origin_name"],
            "aliases": view["aliases"],
            "source_type": view["source_type"],
            "status": view["status"],
            "pts_range": view["pts_range"],
            "rejections": view["rejections"],
            "counts": dict(scoped_index["counts"]),
        }
        if view["source_metadata"] is not None:
            source_payload["source_metadata"] = view["source_metadata"]
        if view["sidecars"]:
            source_payload["sidecars"] = view["sidecars"]
        atomic_json(source_root / "source.json", source_payload)
        source_results[video_id] = {
            "source_path": directory + "/source.json",
            "reports": {"summary": directory + "/reports/summary.json",
                        "stages": stage_paths},
            "status": view["status"],
            "origin_name": view["origin_name"],
            "reasons": view["reasons"],
            "counts": {"sequences": len(local_rows),
                       "frames": sum(row["frames"] for row in local_rows)},
        }
    return {"root_reports": root_reports, "sources": source_results,
            "evidence": evidence_rows}

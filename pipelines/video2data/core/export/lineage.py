"""Read-only lineage view of one Run from its persisted receipts."""
import json
import uuid
from pathlib import Path
from urllib.parse import quote

from video2data.core.shared.lineage.naming import dataset_name, wire_namespace
from video2data.core.shared.storage.local import read_json
from video2data.core.stages.registry import VIDEO_ORDER


def lineage_view(root: Path, run_id: str) -> dict:
    """Return the recorded lineage of one current run; never writes or calls models."""
    root = Path(root)
    normalized_run_id = str(uuid.UUID(str(run_id)))
    run = root / "runs" / normalized_run_id
    if not run.is_dir():
        raise FileNotFoundError("run_not_available")
    return run_lineage(run, normalized_run_id)


def run_lineage(run: Path, run_id: str) -> dict:
    """Read lineage directly from one run directory without resolving a root."""
    run = Path(run)
    if not run.is_dir():
        raise FileNotFoundError("run_not_available")
    normalized_run_id = str(run_id)
    config = read_json(run / "config.json") if (run / "config.json").is_file() else {}
    identity = read_json(run / "identity.json") if (run / "identity.json").is_file() else {}
    state = read_json(run / "state.json") if (run / "state.json").is_file() else {}
    history_path = run / "stage_history.json"
    history = read_json(history_path) if history_path.is_file() else []
    if not isinstance(history, list):
        history = []
    by_stage = {}
    for entry in history:
        if isinstance(entry, dict) and isinstance(entry.get("stage"), str):
            by_stage[entry["stage"]] = entry
    ordered = list(VIDEO_ORDER) + [name for name in by_stage
                                   if name not in VIDEO_ORDER]
    stages = []
    for name in ordered:
        entry = by_stage.get(name)
        if entry is None:
            state_file = run / "stages" / (name + ".state.json")
            if state_file.is_file():
                try:
                    saved = read_json(state_file)
                except (OSError, ValueError, json.JSONDecodeError):
                    saved = {}
                if isinstance(saved, dict) and (
                        saved.get("execution") or saved.get("run_id")):
                    entry = saved
            elif state.get("failed_stage") == name:
                entry = {"stage": name, "execution": "failed",
                         "run_id": None, "input_dataset": None,
                         "output_dataset": None, "manifest_uri": None,
                         "reason": state.get("error_code") or "stage_failed"}
        if entry is None:
            stages.append({"stage": name, "execution": "not_executed",
                           "run_id": None, "input_dataset": None,
                           "output_dataset": None, "manifest_uri": None,
                           "reason": None, "error_code": None})
            continue
        stages.append({
            "stage": name,
            "execution": entry.get("execution") or "not_executed",
            "run_id": entry.get("run_id"),
            "input_dataset": entry.get("input_dataset"),
            "output_dataset": entry.get("output_dataset"),
            "manifest_uri": entry.get("manifest_uri"),
            "reason": entry.get("reason") or entry.get("error_code"),
            "error_code": entry.get("error_code"),
        })
    receipts = []
    receipt_root = run / "sequence_exports"
    if receipt_root.is_dir():
        for path in sorted(receipt_root.glob("*.json")):
            try:
                receipt = read_json(path)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if isinstance(receipt, dict) \
                    and str(receipt.get("run_id")) == normalized_run_id:
                receipts.append(receipt)
    dataset = None
    for receipt in receipts:
        if dataset is None or receipt.get("execution") == "succeeded":
            dataset = {
                "dataset_id": receipt.get("dataset_id"),
                "dataset_dir": receipt.get("dataset_dir"),
                "manifest_uri": receipt.get("manifest_uri"),
                "manifest_sha256": receipt.get("manifest_sha256"),
                "execution": receipt.get("execution"),
            }
    namespace = config.get("namespace")
    wire_namespace_name = (wire_namespace(namespace)
                           if isinstance(namespace, str) and namespace else None)
    lineage_dataset = (dataset_name(config, dataset["dataset_id"])
                       if dataset and dataset.get("dataset_id") else None)
    raw_graph_url = None
    if wire_namespace_name and lineage_dataset:
        raw_graph_url = (
            "http://127.0.0.1:13000/lineage/dataset/"
            + quote(wire_namespace_name, safe="") + "/"
            + quote(lineage_dataset, safe="") + "?depth=10&raw=1")
    return {
        "run_id": str(run_id),
        "namespace": namespace,
        "wire_namespace": wire_namespace_name,
        "execution": state.get("execution"),
        "failed_stage": state.get("failed_stage"),
        "error_code": state.get("error_code"),
        "stages": stages,
        "dataset": dataset,
        "sequence_exports": receipts,
        "lineage_dataset": lineage_dataset,
        "raw_graph_url": raw_graph_url,
        "code_sha256": identity.get("code_sha256"),
    }

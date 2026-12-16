"""Offline package lineage snapshot and graph validation."""
import json

from video2data.shared.lineage.package import (
    RUN_LINEAGE_SCHEMA,
    build_package_lineage,
    validate_package_lineage,
)

DATASET = "dataset_" + "0" * 24


def sample_snapshot(with_lineage=True):
    reports = {"run_id": "run_1", "stages": {
        name: {"execution": "succeeded"}
        for name in ("register", "quality", "analysis", "vipe")}}
    snapshot = {"reports": reports, "run_id": "run_1",
                "processing_complete": True}
    if with_lineage:
        snapshot["lineage"] = {
            "run_id": "run_1", "namespace": "ns", "wire_namespace": "ns",
            "code_sha256": "c" * 64, "execution": "processed",
            "stages": [
                {"stage": "register", "execution": "succeeded",
                 "run_id": "11111111-1111-1111-1111-111111111111",
                 "input_dataset": "source_abc", "output_dataset": "register_def",
                 "reason": None, "error_code": None},
                {"stage": "quality", "execution": "failed", "run_id": None,
                 "input_dataset": "register_def", "output_dataset": None,
                 "reason": "decode_failed", "error_code": "decode_failed"},
            ],
        }
    return snapshot


def test_package_lineage_builds_offline_stages_and_graph():
    payload = build_package_lineage(
        sample_snapshot(), {"dataset_id": DATASET})
    assert payload["schema"] == RUN_LINEAGE_SCHEMA
    assert payload["dataset"] == {
        "dataset_id": DATASET, "manifest": "manifest.json"}
    assert [row["stage"] for row in payload["stages"]] == ["register", "quality"]
    assert payload["stages"][1]["execution"] == "failed"
    nodes = {node["id"]: node for node in payload["graph"]["nodes"]}
    job = "job:register:11111111-1111-1111-1111-111111111111"
    assert nodes["dataset:source_abc"]["kind"] == "dataset"
    assert nodes[job] == {
        "id": job, "kind": "job", "name": "register",
        "stage": "register", "execution": "succeeded",
        "run_id": "11111111-1111-1111-1111-111111111111"}
    assert {"from": "dataset:source_abc", "to": job,
            "relation": "input"} in payload["graph"]["edges"]
    assert {"from": job, "to": "dataset:register_def",
            "relation": "output"} in payload["graph"]["edges"]
    assert "dataset:" + DATASET in nodes
    text = json.dumps(payload, ensure_ascii=False)
    for forbidden in ("http://", "https://", "file://", "/out/",
                      "dataset_dir", "raw_graph_url"):
        assert forbidden not in text
    assert validate_package_lineage(payload, DATASET) == []


def test_package_lineage_falls_back_to_report_stages():
    payload = build_package_lineage(
        sample_snapshot(with_lineage=False), {"dataset_id": DATASET})
    assert [row["stage"] for row in payload["stages"]] == [
        "register", "quality", "analysis", "vipe"]
    assert all(row["execution"] == "succeeded" for row in payload["stages"])
    assert payload["run_id"] == "run_1"
    assert validate_package_lineage(payload, DATASET) == []


def test_package_lineage_rejects_bad_payload():
    payload = build_package_lineage(
        sample_snapshot(), {"dataset_id": DATASET})
    bad_schema = dict(payload, schema="other")
    assert "lineage_schema_invalid" in validate_package_lineage(
        bad_schema, DATASET)
    bad_dataset = dict(
        payload, dataset={"dataset_id": "dataset_other",
                          "manifest": "manifest.json"})
    assert "lineage_dataset_mismatch" in validate_package_lineage(
        bad_dataset, DATASET)
    bad_graph = dict(
        payload, graph={"nodes": [], "edges": [
            {"from": "a", "to": "b", "relation": "input"}]})
    assert "lineage_graph_invalid" in validate_package_lineage(
        bad_graph, DATASET)
    leaked = json.loads(json.dumps(payload))
    leaked["namespace"] = "http://127.0.0.1:13000"
    assert "lineage_external_reference" in validate_package_lineage(
        leaked, DATASET)

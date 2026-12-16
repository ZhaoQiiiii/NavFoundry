"""Frozen, offline lineage snapshot embedded in exported sequence packages."""
import json

RUN_LINEAGE_SCHEMA = "zero-foundry/run-lineage"
STAGE_ORDER = ("register", "quality", "analysis", "vipe")
STAGE_FIELDS = ("stage", "execution", "run_id", "input_dataset",
                "output_dataset", "reason", "error_code")
EXTERNAL_PREFIXES = ("http://", "https://", "file://")


def normalized_stage(row):
    return {
        "stage": str(row.get("stage") or ""),
        "execution": (row.get("execution")
                      if isinstance(row.get("execution"), str)
                      else "not_executed"),
        "run_id": row.get("run_id"),
        "input_dataset": row.get("input_dataset"),
        "output_dataset": row.get("output_dataset"),
        "reason": row.get("reason"),
        "error_code": row.get("error_code"),
    }


def report_stages(snapshot):
    reports = snapshot.get("reports") if isinstance(snapshot, dict) else {}
    raw = reports.get("stages") if isinstance(reports, dict) else {}
    if not isinstance(raw, dict):
        return []
    names = [name for name in STAGE_ORDER if name in raw]
    names += sorted(name for name in raw if name not in STAGE_ORDER)
    return [normalized_stage(dict(raw.get(name) or {}, stage=name))
            for name in names]


def snapshot_stages(snapshot):
    base = snapshot.get("lineage") if isinstance(snapshot, dict) else None
    if isinstance(base, dict) and isinstance(base.get("stages"), list):
        return [normalized_stage(row) for row in base["stages"]
                if isinstance(row, dict) and isinstance(row.get("stage"), str)]
    return report_stages(snapshot)


def build_graph(stages, dataset_id):
    nodes, node_ids, edges = [], set(), []

    def add_node(node):
        if node["id"] not in node_ids:
            node_ids.add(node["id"])
            nodes.append(node)

    for stage in stages:
        job_id = "job:%s:%s" % (stage["stage"], stage.get("run_id") or "none")
        input_name = stage.get("input_dataset")
        if isinstance(input_name, str) and input_name:
            input_id = "dataset:" + input_name
            add_node({"id": input_id, "kind": "dataset", "name": input_name})
            edges.append({"from": input_id, "to": job_id,
                          "relation": "input"})
        add_node({"id": job_id, "kind": "job", "name": stage["stage"],
                  "stage": stage["stage"],
                  "execution": stage["execution"],
                  "run_id": stage.get("run_id")})
        output_name = stage.get("output_dataset")
        if isinstance(output_name, str) and output_name:
            output_id = "dataset:" + output_name
            add_node({"id": output_id, "kind": "dataset",
                      "name": output_name})
            edges.append({"from": job_id, "to": output_id,
                          "relation": "output"})
    dataset_name = str(dataset_id)
    add_node({"id": "dataset:" + dataset_name, "kind": "dataset",
              "name": dataset_name})
    return {"nodes": nodes, "edges": edges}


def build_package_lineage(snapshot, index):
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    base = snapshot.get("lineage")
    base = base if isinstance(base, dict) else {}
    reports = snapshot.get("reports")
    reports = reports if isinstance(reports, dict) else {}
    run_id = (base.get("run_id") or reports.get("run_id")
              or snapshot.get("run_id") or "")
    dataset_id = str(index["dataset_id"])
    stages = snapshot_stages(snapshot)
    return {
        "schema": RUN_LINEAGE_SCHEMA,
        "run_id": str(run_id),
        "namespace": base.get("namespace"),
        "wire_namespace": base.get("wire_namespace"),
        "code_sha256": base.get("code_sha256"),
        "execution": base.get("execution"),
        "stages": stages,
        "dataset": {"dataset_id": dataset_id, "manifest": "manifest.json"},
        "graph": build_graph(stages, dataset_id),
    }


def validate_package_lineage(payload, dataset_id):
    errors = []
    if not isinstance(payload, dict) \
            or payload.get("schema") != RUN_LINEAGE_SCHEMA:
        errors.append("lineage_schema_invalid")
    if not isinstance(payload, dict):
        return errors
    if payload.get("dataset") != {
            "dataset_id": str(dataset_id), "manifest": "manifest.json"}:
        errors.append("lineage_dataset_mismatch")
    stages = payload.get("stages")
    valid_stages = isinstance(stages, list)
    if valid_stages:
        for row in stages:
            if not isinstance(row, dict) \
                    or not isinstance(row.get("stage"), str) \
                    or not row.get("stage") \
                    or not isinstance(row.get("execution"), str) \
                    or not row.get("execution"):
                valid_stages = False
                break
            for key in ("run_id", "input_dataset", "output_dataset",
                        "reason", "error_code"):
                if row.get(key) is not None \
                        and not isinstance(row.get(key), str):
                    valid_stages = False
                    break
            if not valid_stages:
                break
    if not valid_stages:
        errors.append("lineage_stages_invalid")
    graph = payload.get("graph")
    valid_graph = isinstance(graph, dict) \
        and isinstance(graph.get("nodes"), list) \
        and isinstance(graph.get("edges"), list)
    if valid_graph:
        node_ids = []
        for node in graph["nodes"]:
            if not isinstance(node, dict) \
                    or not isinstance(node.get("id"), str) \
                    or not node.get("id") \
                    or node.get("kind") not in {"dataset", "job"}:
                valid_graph = False
                break
            node_ids.append(node["id"])
        if valid_graph and len(node_ids) != len(set(node_ids)):
            valid_graph = False
        if valid_graph:
            known = set(node_ids)
            for edge in graph["edges"]:
                if not isinstance(edge, dict) \
                        or not isinstance(edge.get("from"), str) \
                        or not isinstance(edge.get("to"), str) \
                        or edge.get("from") not in known \
                        or edge.get("to") not in known \
                        or not isinstance(edge.get("relation"), str):
                    valid_graph = False
                    break
    if not valid_graph:
        errors.append("lineage_graph_invalid")
    text = json.dumps(payload, ensure_ascii=False)
    if any(prefix in text for prefix in EXTERNAL_PREFIXES):
        errors.append("lineage_external_reference")
    return errors

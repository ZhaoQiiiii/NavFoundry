"""血缘公共层：将输入、处理和输出关系封装成 OpenLineage 事件。

调用方先 enqueue 落盘，再 drain 发送到 Marquez；PG 由 Marquez 管理，
这里不直接写数据库。断线只重放事件，不让上层重新渲染视频或调用模型。
Manifest 存文件/帧级细节，事件存运行之间的关系，两者用 ID 和摘要连接。
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from urllib.parse import quote, unquote, urlsplit
import uuid

import requests
from video2data.core.shared.lineage.naming import wire_event

from video2data.core.shared.storage.local import atomic_json, canonical, digest, fsync_dir, locked, read_json, sha256

PRODUCER = "https://github.com/OpenLineage/OpenLineage/tree/1.52.0/client/python"
SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"
CUSTOM_SCHEMAS = {
    "drone_execution": "drone-run.7907ff0543b9fbf8be3f18c1f7f3c33330d1f6811d31314f45a146f35e6f54bf.json",
    "drone_manifest": "drone-dataset.ac51542ecd91758836c5cfccb5e6d857adbd77d392a25ac1b6af2cac59b468a4.json",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def clean_error(error):
    # Persist neither request URLs nor exception messages that may contain
    # signed URLs, credentials, headers or arbitrary remote response bodies.
    kind = type(error).__name__
    code = getattr(error, "code", "operation_failed")
    return {"type": kind if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", kind) else "Error",
            "code": code if isinstance(code, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code) else "operation_failed"}


def _text(value, field):
    if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
        raise ValueError("invalid_" + field)
    return value


def _uuid(value):
    _text(value, "run_id")
    if str(uuid.UUID(value)) != value.lower():
        raise ValueError("invalid_run_id")


def _safe_uri(value, field, local_exists=False):
    _text(value, field)
    parsed = urlsplit(value)
    if parsed.scheme not in {"file", "https", "http"} or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("invalid_" + field)
    if parsed.scheme == "file":
        if parsed.netloc not in {"", "localhost"} or not Path(unquote(parsed.path)).is_absolute():
            raise ValueError("invalid_" + field)
        if local_exists and not Path(unquote(parsed.path)).is_file():
            raise ValueError("missing_" + field)
    elif not parsed.hostname:
        raise ValueError("invalid_" + field)
    return value


def _schema_uri(name):
    path = SCHEMAS / CUSTOM_SCHEMAS[name]
    expected = path.name.split(".")[-2]
    if sha256(path) != expected:
        raise ValueError("custom_schema_hash_mismatch")
    return path.as_uri()


def _facet(facet, name):
    if not isinstance(facet, dict):
        raise ValueError("invalid_facet_" + name)
    _safe_uri(facet.get("_producer"), "facet_producer")
    schema = _text(facet.get("_schemaURL"), "facet_schema")
    schema_uri = urlsplit(schema)
    if schema_uri.scheme not in {"file", "http", "https"} or schema_uri.username or schema_uri.password or schema_uri.query:
        raise ValueError("invalid_facet_schema_uri")
    if name in CUSTOM_SCHEMAS and schema.endswith("/" + CUSTOM_SCHEMAS[name]):
        import jsonschema
        path = Path(unquote(urlsplit(schema).path))
        if path.name != CUSTOM_SCHEMAS[name] or sha256(path) != path.name.split(".")[-2]:
            raise ValueError("custom_schema_hash_mismatch")
        jsonschema.Draft202012Validator(read_json(path)).validate(facet)
    if name == "parent":
        _uuid(facet.get("run", {}).get("runId"))
        for field in ("namespace", "name"):
            _text(facet.get("job", {}).get(field), "parent_job_" + field)
    elif name == "sourceCodeLocation":
        _text(facet.get("type"), "source_location_type")
        _safe_uri(facet.get("url"), "source_location")
    elif name == "errorMessage":
        message = facet.get("message", "")
        if not re.fullmatch(r"(?:pipeline_failed|pipeline_aborted)(?::[a-z][a-z0-9_]{0,63})?", message):
            raise ValueError("unsafe_error_message")
        if facet.get("programmingLanguage") != "python" or facet.get("stackTrace"):
            raise ValueError("unsafe_error_details")
    elif name == "version":
        _text(facet.get("datasetVersion"), "dataset_version")
    elif name == "outputStatistics":
        if not any(k in facet for k in ("rowCount", "size", "fileCount")):
            raise ValueError("empty_output_statistics")
        for key in ("rowCount", "size", "fileCount"):
            if key in facet and (type(facet[key]) is not int or facet[key] < 0):
                raise ValueError("invalid_output_statistics")
    elif name == "dataQualityAssertions":
        assertions = facet.get("assertions")
        if not isinstance(assertions, list) or not assertions:
            raise ValueError("invalid_quality_assertions")
        for row in assertions:
            _text(row.get("assertion"), "quality_assertion")
            if type(row.get("success")) is not bool:
                raise ValueError("invalid_quality_assertion_result")
            if "column" in row and row["column"] is not None:
                _text(row["column"], "quality_column")


def safe_endpoint(value):
    p = urlsplit(value)
    if p.scheme not in {"http", "https"} or not p.hostname or p.username or p.password or p.query or p.fragment:
        raise ValueError("invalid_lineage_endpoint")
    return value.rstrip("/")


def validate_event(payload):
    from openlineage.client.run import RunEvent, Run, Job, InputDataset, OutputDataset, RunState
    # SDK 1.52 provides serialization, not Serde.from_json. Reconstruct the
    # typed wire objects to apply its UUID, datetime and required-field checks.
    if not isinstance(payload, dict):
        raise ValueError("invalid_event")
    canonical(payload)  # Reject NaN/Infinity before serialization or persistence.
    _uuid(payload.get("run", {}).get("runId"))
    _safe_uri(payload.get("producer"), "producer")
    schema_uri = urlsplit(_text(payload.get("schemaURL"), "event_schema"))
    if schema_uri.scheme not in {"http", "https"} or not schema_uri.hostname or schema_uri.username or schema_uri.password or schema_uri.query:
        raise ValueError("invalid_event_schema")
    event_time = _text(payload.get("eventTime"), "event_time")
    if datetime.fromisoformat(event_time.replace("Z", "+00:00")).tzinfo is None:
        raise ValueError("event_time_requires_timezone")
    for obj in [payload.get("job", {}), *payload.get("inputs", []), *payload.get("outputs", [])]:
        for key in ("namespace", "name"):
            _text(obj.get(key), key)
        for key, value in obj.get("facets", {}).items():
            _facet(value, key)
        for key, value in obj.get("outputFacets", {}).items():
            _facet(value, key)
    for key, value in payload["run"].get("facets", {}).items():
        _facet(value, key)
    if "parent" in payload["run"].get("facets", {}) and payload["run"]["facets"]["parent"]["run"]["runId"] == payload["run"]["runId"]:
        raise ValueError("self_parent_run")
    RunEvent(eventType=RunState(payload["eventType"]), eventTime=payload["eventTime"],
             run=Run(**payload["run"]), job=Job(**payload["job"]), producer=payload["producer"],
             inputs=[InputDataset(**v) for v in payload.get("inputs", [])],
             outputs=[OutputDataset(**v) for v in payload.get("outputs", [])])
    return payload


def make_event(state, event_type, output=None):
    from openlineage.client.run import Run, Job, Dataset, RunEvent, RunState
    from openlineage.client import facet_v2
    from openlineage.client.serde import Serde
    run = Run(runId=state["run_id"])
    job_facets = {}
    if state.get("source_code_location"):
        location = state["source_code_location"]
        _safe_uri(location["url"], "source_location", local_exists=True)
        job_facets["sourceCodeLocation"] = facet_v2.source_code_location_job.SourceCodeLocationJobFacet(
            type=location["type"], url=location["url"], producer=PRODUCER)
    job = Job(namespace=state["namespace"], name=state["job_name"], facets=job_facets)
    if state.get("parent_job"):
        if not state.get("parent_run_id"):
            raise ValueError("parent_job_requires_run_id")
        parent = state["parent_job"]
        run.facets["parent"] = facet_v2.parent_run.ParentRunFacet(
            run=facet_v2.parent_run.Run(runId=state["parent_run_id"]),
            job=facet_v2.parent_run.Job(namespace=parent["namespace"], name=parent["name"]), producer=PRODUCER)
    if event_type in {"FAIL", "ABORT"}:
        # Deliberately never interpolate exceptions, URLs, headers or remote bodies.
        code = state.get("error_code", "operation_failed" if event_type == "FAIL" else "cancelled")
        if not isinstance(code, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code):
            code = "operation_failed"
        prefix = "pipeline_failed" if event_type == "FAIL" else "pipeline_aborted"
        run.facets["errorMessage"] = facet_v2.error_message_run.ErrorMessageRunFacet(
            message=prefix + ":" + code, programmingLanguage="python", producer=PRODUCER)
    inputs = [Dataset(namespace=state["namespace"], name=name)
              for name in state.get("input_datasets", [state["input_dataset"]])]
    outputs = [] if output is None else [Dataset(namespace=state["namespace"], name=output)]
    payload = Serde.to_dict(RunEvent(eventTime=utc_now(), producer=PRODUCER,
                                   eventType=RunState(event_type), run=run, job=job,
                                   inputs=inputs, outputs=outputs))
    payload["schemaURL"] = "https://openlineage.io/spec/2-0-2/OpenLineage.json#/$defs/RunEvent"
    schema_url = _schema_uri("drone_execution")
    payload["run"].setdefault("facets", {})["drone_execution"] = {
        "_producer": PRODUCER, "_schemaURL": schema_url,
        "batch_id": state["batch_id"], "code_sha256": state["code_sha256"],
        "parameters_sha256": digest(state["parameters"]), "stage": state["stage"],
        "parent_run_id": state.get("parent_run_id"), "manifest_uri": state.get("manifest_uri"),
        # Legacy WYL persists 'passed'. Normalize only the compatible COMPLETE
        # wire event, never mutate the stored state or turn FAIL into success.
        "processing_status": "succeeded" if event_type == "COMPLETE" and state["processing_status"] == "passed" else state["processing_status"],
        "training_eligible": False,
    }
    if output:
        payload["outputs"][0]["facets"] = {"drone_manifest": {
            "_producer": PRODUCER,
            "_schemaURL": _schema_uri("drone_manifest"),
            "manifest_uri": state["manifest_uri"], "manifest_sha256": state["manifest_sha256"],
            "purpose": "review", "training_eligible": False,
        }}
        version = state.get("dataset_version", "sha256:" + state["manifest_sha256"])
        payload["outputs"][0]["facets"]["version"] = Serde.to_dict(
            facet_v2.dataset_version_dataset.DatasetVersionDatasetFacet(datasetVersion=version, producer=PRODUCER))
        if state.get("output_statistics"):
            statistics = state["output_statistics"]
            payload["outputs"][0]["outputFacets"] = {"outputStatistics": Serde.to_dict(
                facet_v2.output_statistics_output_dataset.OutputStatisticsOutputDatasetFacet(**statistics, producer=PRODUCER))}
        if state.get("quality_assertions"):
            assertions = [facet_v2.data_quality_assertions_dataset.Assertion(**row) for row in state["quality_assertions"]]
            facet = Serde.to_dict(facet_v2.data_quality_assertions_dataset.DataQualityAssertionsDatasetFacet(
                assertions=assertions, producer=PRODUCER))
            payload["outputs"][0]["facets"]["dataQualityAssertions"] = facet
    return validate_event(payload)


class Outbox:
    """一个运行的持久化待发箱。
    pending 为未确认送达，sent 为已收到成功响应；断线恢复沿用原事件与 Run ID。
    """
    def __init__(self, root, endpoint):
        self.root = Path(root)
        self.endpoint = safe_endpoint(endpoint)
        for name in ("pending", "sent"):
            (self.root / name).mkdir(parents=True, exist_ok=True)

    def enqueue(self, event):
        """校验事件并先保存到本地；相同事件不重复入队。
        已 COMPLETE/FAIL/ABORT 的 Run 不能再被写活，新的计算尝试用新 UUID。
        """
        validate_event(event)
        key = digest(event)
        with locked(self.root / "outbox.lock"):
            for folder in ("pending", "sent"):
                matches = list((self.root / folder).glob("*-" + key + ".json"))
                if matches:
                    return matches[0]
            # Exact replay above is idempotent. A new event cannot revive or
            # amend a terminal Run; use a new Run UUID instead. Drain does not
            # rewrite or re-enqueue legacy stored events.
            prior = [read_json(p) for folder in ("pending", "sent")
                     for p in (self.root / folder).glob("*.json")]
            prior = [e for e in prior if e["run"]["runId"] == event["run"]["runId"]]
            states = [e["eventType"] for e in prior]
            if any(s in {"COMPLETE", "FAIL", "ABORT"} for s in states):
                raise ValueError("run_already_terminal_create_new_run")
            if event["eventType"] == "START" and "START" in states:
                raise ValueError("duplicate_start_create_new_run")
            if event["eventType"] in {"RUNNING", "COMPLETE", "FAIL", "ABORT"} and "START" not in states:
                raise ValueError("run_requires_start_event")
            seq_path = self.root / "sequence.json"
            # A crash can occur between event fsync and sequence-file fsync.
            # Recover the high-water mark from both durable directories.
            used = [int(p.name.split("-", 1)[0]) for d in ("pending", "sent")
                    for p in (self.root / d).glob("*.json")]
            seq = max(used, default=-1) + 1
            target = self.root / "pending" / f"{seq:08d}-{key}.json"
            atomic_json(target, event)
            atomic_json(seq_path, {"next": seq + 1})
            return target

    def drain(self, attempts=3):
        """按顺序发送已落盘事件，成功后移到 sent，失败保留 pending。
        服务端收到但客户端没收到响应时可能重发，因此这是可重放交付，不承诺恰好一次。
        这里只发事件，绝不重新调用业务算子。
        """
        if type(attempts) is not int or attempts < 1:
            raise ValueError("attempts_must_be_positive_integer")
        delivered, error = 0, None
        with locked(self.root / "outbox.lock"):
            for path in sorted((self.root / "pending").glob("*.json")):
                event = read_json(path)
                validate_event(event)
                success = False
                for attempt in range(attempts):
                    try:
                        wire = wire_event(event)
                        validate_event(wire)
                        if wire != event:
                            # Preserve both hashes and exact transport bytes. Source pending/sent
                            # records, UUIDs, event times, manifests and operator outputs never change.
                            atomic_json(self.root / 'transport' / path.name, {
                                'source_event_sha256':digest(event),'wire_event_sha256':digest(wire),
                                'reason':'marquez_ascii_namespace_compatibility','event':wire})
                        r = requests.post(self.endpoint + "/api/v1/lineage", data=canonical(wire),
                                          headers={"Content-Type": "application/json"}, timeout=(3, 10),
                                          allow_redirects=False)
                        if 200 <= r.status_code < 300:
                            success = True
                            error = None
                            break
                        error = {"type": "HTTPError", "status": r.status_code}
                        if r.status_code != 429 and r.status_code < 500:
                            break
                    except requests.RequestException as exc:
                        error = clean_error(exc)
                    if attempt + 1 < attempts:
                        time.sleep(min(2 ** attempt, 4))
                if not success:
                    break
                path.rename(self.root / "sent" / path.name)
                fsync_dir(self.root / "pending")
                fsync_dir(self.root / "sent")
                delivered += 1
            report = {"delivered_now": delivered, "pending": self.pending,
                      "sent": len(list((self.root / "sent").glob("*.json"))), "last_error": error}
            atomic_json(self.root / "delivery_audit.json", report)
            return report

    @property
    def pending(self):
        return len(list((self.root / "pending").glob("*.json")))


def query_run(endpoint, run_id):
    uuid.UUID(run_id)
    r = requests.get(safe_endpoint(endpoint) + "/api/v1/jobs/runs/" + quote(run_id, safe=""),
                     timeout=(3, 10), allow_redirects=False)
    r.raise_for_status()
    return r.json()


def query_graph(endpoint, namespace, job_name):
    r = requests.get(safe_endpoint(endpoint) + "/api/v1/lineage",
                     params={"nodeId": f"job:{namespace}:{job_name}", "depth": 1},
                     timeout=(3, 10), allow_redirects=False)
    r.raise_for_status()
    return r.json()


def query_dataset_version(endpoint, identity):
    uri = "/api/v1/namespaces/" + quote(identity["namespace"],safe="") + "/datasets/" + quote(identity["name"],safe="")
    r = requests.get(safe_endpoint(endpoint)+uri+"/versions/"+quote(identity["version"],safe=""),timeout=(3,10),allow_redirects=False)
    r.raise_for_status()
    return r.json()

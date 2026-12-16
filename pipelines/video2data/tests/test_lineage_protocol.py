"""Protocol-only fixtures: not drone observations or training acceptance."""
import copy
import json
from pathlib import Path
import uuid
from unittest.mock import patch

import pytest
import requests

from video2data.shared.lineage.client import Outbox, clean_error, make_event, validate_event


def state():
    return dict(run_id=str(uuid.uuid4()), namespace="unit_protocol_only", job_name="fixture_job",
        input_dataset="synthetic_fixture", code_sha256="a" * 64, parameters={}, batch_id="fixture",
        stage="fixture", processing_status="running", schema_base_url="http://localhost/schemas")


def test_lifecycle_event_types_and_custom_schema():
    s = state()
    for status in ("OTHER", "START", "RUNNING", "COMPLETE", "FAIL", "ABORT"):
        event = make_event(s, status)
        assert event["eventType"] == status
        assert ".7907ff05" in event["run"]["facets"]["drone_execution"]["_schemaURL"]
        assert "sourceCode" not in event["job"].get("facets", {})


def test_standard_parent_requires_explicit_identity():
    s = state(); s["parent_run_id"] = str(uuid.uuid4())
    assert "parent" not in make_event(s, "START")["run"]["facets"]
    s["parent_job"] = {"namespace": "parent_ns", "name": "parent_job"}
    parent = make_event(s, "START")["run"]["facets"]["parent"]
    assert parent["run"]["runId"] == s["parent_run_id"]
    assert parent["job"]["name"] == "parent_job"
    assert "1-2-0/ParentRunFacet" in parent["_schemaURL"]


def test_real_archive_source_location(tmp_path):
    p = tmp_path / "frozen.zip"; p.write_bytes(b"fixture")
    s = state(); s["source_code_location"] = {"type": "archive", "url": p.as_uri()}
    facet = make_event(s, "START")["job"]["facets"]["sourceCodeLocation"]
    assert facet["url"] == p.as_uri() and facet["type"] == "archive"
    assert "sourceCode" not in make_event(s, "START")["job"]["facets"]


@pytest.mark.parametrize("terminal", ["FAIL", "ABORT"])
def test_safe_error_no_raw_message(terminal):
    s = state(); s["error_code"] = "https://user:SECRET@example.org?token=SECRET"
    event = make_event(s, terminal)
    assert "SECRET" not in json.dumps(event)
    assert "stackTrace" not in event["run"]["facets"]["errorMessage"]
    assert clean_error(requests.ConnectionError("token=SECRET")) == {"type": "ConnectionError", "code": "operation_failed"}


def test_version_stats_quality_only_when_evidenced():
    s = state(); s.update(manifest_uri="file:///tmp/manifest.json", manifest_sha256="b" * 64)
    output = make_event(s, "COMPLETE", "review_dataset")["outputs"][0]
    assert output["facets"]["version"]["datasetVersion"] == "sha256:" + "b" * 64
    assert "outputFacets" not in output
    assert "dataQualityAssertions" not in output["facets"]
    s["output_statistics"] = {"fileCount": 2, "size": 10}
    s["quality_assertions"] = [{"assertion": "fixture_file_hash_check", "success": True}]
    output = make_event(s, "COMPLETE", "review_dataset")["outputs"][0]
    assert output["outputFacets"]["outputStatistics"]["fileCount"] == 2
    assert output["facets"]["dataQualityAssertions"]["assertions"][0]["success"] is True


@pytest.mark.parametrize("damage", ["uuid", "name", "time", "parent", "stats", "error"])
def test_malformed_events_are_rejected(damage):
    s = state(); s.update(manifest_uri="file:///tmp/m.json", manifest_sha256="b" * 64)
    event = make_event(s, "COMPLETE", "output")
    if damage == "uuid": event["run"]["runId"] = "not-uuid"
    elif damage == "name": event["job"]["name"] = ""
    elif damage == "time": event["eventTime"] = "2026-10-16T00:00:00"
    elif damage == "parent":
        s["parent_job"] = {"namespace": "ns", "name": "parent"}; s["parent_run_id"] = s["run_id"]
        with pytest.raises(ValueError): make_event(s, "START")
        return
    elif damage == "stats":
        s["output_statistics"] = {"fileCount": -1}
        with pytest.raises(ValueError): make_event(s, "COMPLETE", "output")
        return
    elif damage == "error":
        event = make_event(s, "FAIL"); event["run"]["facets"]["errorMessage"]["message"] = "token=SECRET"
    with pytest.raises((ValueError, TypeError)): validate_event(event)


def response(status):
    value = requests.Response(); value.status_code = status
    value._content = b"private token=SECRET"
    return value


def test_offline_replay_identical_event_and_dedup(tmp_path):
    box = Outbox(tmp_path, "http://127.0.0.1:1")
    event = make_event(state(), "START")
    p = box.enqueue(event); original = p.read_bytes()
    assert box.enqueue(event) == p
    with patch("video2data.shared.lineage.client.requests.post", side_effect=requests.ConnectionError("SECRET")):
        assert box.drain(attempts=1)["pending"] == 1
    assert p.read_bytes() == original
    with patch("video2data.shared.lineage.client.requests.post", return_value=response(201)) as post:
        report = box.drain(attempts=1)
        assert report["pending"] == 0 and report["last_error"] is None
        assert b"SECRET" not in (tmp_path / "delivery_audit.json").read_bytes()
        assert post.call_args.kwargs["allow_redirects"] is False
    box.enqueue(event)
    assert box.pending == 0 and len(list((tmp_path / "sent").glob("*.json"))) == 1


@pytest.mark.parametrize("status", [429, 500])
def test_transient_status_retries_and_recovers(tmp_path, status):
    box = Outbox(tmp_path, "http://127.0.0.1:1"); box.enqueue(make_event(state(), "START"))
    with patch("video2data.shared.lineage.client.requests.post", side_effect=[response(status), response(201)]) as post, patch("video2data.shared.lineage.client.time.sleep"):
        report = box.drain(attempts=2)
    assert post.call_count == 2 and report["pending"] == 0 and report["last_error"] is None


def test_bad_request_preserved_not_retried(tmp_path):
    box = Outbox(tmp_path, "http://127.0.0.1:1"); p = box.enqueue(make_event(state(), "START"))
    with patch("video2data.shared.lineage.client.requests.post", return_value=response(400)) as post:
        report = box.drain(attempts=3)
    assert post.call_count == 1 and p.is_file() and report["pending"] == 1
    assert report["last_error"] == {"type": "HTTPError", "status": 400}
    assert "SECRET" not in json.dumps(report)


def test_legacy_schema_replay_is_not_rewritten(tmp_path):
    event = make_event(state(), "START")
    event["run"]["facets"]["drone_execution"]["_schemaURL"] = "http://localhost/schemas/legacy-run.json"
    event["job"]["facets"] = {"sourceCode": {"_producer": event["producer"], "_schemaURL": "https://example.org/legacy.json", "language": "python", "source": "bundle_sha256=" + "a" * 64}}
    box = Outbox(tmp_path, "http://127.0.0.1:1"); p = box.enqueue(event)
    assert json.loads(p.read_text()) == event


def test_attempts_must_be_positive(tmp_path):
    with pytest.raises(ValueError): Outbox(tmp_path, "http://127.0.0.1:1").drain(attempts=0)


@pytest.mark.parametrize("terminal", ["COMPLETE", "FAIL", "ABORT"])
def test_terminal_guard_allows_only_exact_replay(tmp_path, terminal):
    s = state(); box = Outbox(tmp_path, "http://127.0.0.1:1")
    box.enqueue(make_event(s, "OTHER")); box.enqueue(make_event(s, "START"))
    terminal_event = make_event(s, terminal); original = box.enqueue(terminal_event)
    assert box.enqueue(terminal_event) == original
    for event_type in ("OTHER", "START", "RUNNING", "COMPLETE", "FAIL", "ABORT"):
        with pytest.raises(ValueError, match="run_already_terminal"):
            box.enqueue(make_event(s, event_type))


def test_missing_start_and_new_duplicate_start_rejected(tmp_path):
    s = state(); box = Outbox(tmp_path, "http://127.0.0.1:1")
    with pytest.raises(ValueError, match="requires_start"):
        box.enqueue(make_event(s, "COMPLETE"))
    box.enqueue(make_event(s, "START"))
    with pytest.raises(ValueError, match="duplicate_start"):
        box.enqueue(make_event(s, "START"))


def test_legacy_wyl_completed_state_is_normalized_without_mutation():
    s = state(); s.update(processing_status="passed", manifest_uri="file:///tmp/wyl.json", manifest_sha256="b" * 64)
    original = copy.deepcopy(s)
    event = make_event(s, "COMPLETE", "wyl_review")
    assert event["run"]["facets"]["drone_execution"]["processing_status"] == "succeeded"
    assert s == original
    with pytest.raises(Exception):
        make_event(s, "FAIL")

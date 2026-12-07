"""Opt-in write-once delivery of an already published run to an output prefix.

Delivery never re-renders and never emits OpenLineage events: the run is
terminal, and its lineage stays the processing Run. Delivery status is a
separate field from processing/publication/lineage status.

Prefix layout (``<delivery_uri>`` must end with ``/<run_id>/``):
  data/<published files>        byte-identical copies of published/<run_id>/
  schemas/<facet schemas>
  reports/LINEAGE_DELIVERY_AUDIT.json
  reports/RUN_MANIFEST.json     written last; its presence marks completion
"""
from pathlib import Path
import tempfile

from video2data.common.lineage.client import Outbox, clean_error, utc_now
from video2data.common.storage.local import atomic_json, canonical, digest, local_path, read_json, safe_child, sha256
from video2data.common.storage.objects import check_key, open_store, split_prefix
from video2data.common.storage.secret_scan import SecretFound, scan_bytes, scan_file
from video2data.tasks.base import DataError
from video2data.tasks.evaluation import require, verify_files, verify_lineage

SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"
RUN_MANIFEST = "reports/RUN_MANIFEST.json"
AUDIT = "reports/LINEAGE_DELIVERY_AUDIT.json"


def check_contract(state, uri):
    """Preflight gate from the practice doc: full prefix, leaf == run_id."""
    split_prefix(uri)
    require(uri.rstrip("/").split("/")[-1] == state["run_id"], "delivery_leaf_must_equal_run_id")
    require(state["processing_status"] == "succeeded" and state["publication_status"] == "published",
            "delivery_requires_published_run")


def plan(state, published):
    manifest = read_json(published / "dataset_manifest.json")
    require(sha256(published / "dataset_manifest.json") == state["manifest_sha256"], "publication_manifest_changed")
    rows = [{"key": "data/" + r["path"], "local": str(published / r["path"]), "size": r["size"], "sha256": r["sha256"]}
            for r in manifest["files"]]
    m = published / "dataset_manifest.json"
    rows.append({"key": "data/dataset_manifest.json", "local": str(m), "size": m.stat().st_size, "sha256": sha256(m)})
    for s in sorted(SCHEMAS.glob("drone-*.json")):
        rows.append({"key": "schemas/" + s.name, "local": str(s), "size": s.stat().st_size, "sha256": sha256(s)})
    return rows


def scan(rows):
    findings = []
    for r in rows:
        findings += scan_file(r["local"], r["key"])
    if findings:
        raise SecretFound(findings)


def lineage_audit(config, run_dir, state):
    box = Outbox(run_dir / "outbox", config.endpoint)
    pending = sorted(p.name for p in (box.root / "pending").glob("*.json"))
    audit = {"run_id": state["run_id"], "namespace": state["namespace"], "job_name": state["job_name"],
             "pending": len(pending), "pending_files": pending,
             "sent": len(list((box.root / "sent").glob("*.json"))), "checked_at": utc_now()}
    try:
        verify_lineage(state, config.endpoint)
        audit["marquez_run_verified"] = True
    except Exception as exc:
        audit.update(marquez_run_verified=False, marquez_error=clean_error(exc))
    audit["passed"] = audit["marquez_run_verified"] and not pending
    return audit


def _report(path, data):
    payload = canonical(data) + b"\n"
    if scan_bytes(payload):
        raise SecretFound([{"file": path.name, "rule": "report"}])
    path.write_bytes(payload)
    return path


def deliver(config, run_dir, uri, store=None):
    """Upload missing objects, then audit, then RUN_MANIFEST (commit marker).

    A non-empty prefix is accepted only if it was started by this run (local
    journal with the same URI) and every existing object is one this run
    planned with matching size and SHA-256. Anything else fails closed.
    """
    run_dir = Path(run_dir)
    state = read_json(run_dir / "state.json")
    check_contract(state, uri)
    store = store or open_store(uri, config.tos_endpoint, config.tos_region)
    published = local_path(state["manifest_uri"]).parent
    verify_files(published, config)
    rows = plan(state, published)
    scan(rows)
    journal_path = run_dir / "delivery" / "journal.json"
    journal = read_json(journal_path) if journal_path.exists() else None
    plan_sha = digest([{k: r[k] for k in ("key", "size", "sha256")} for r in rows])
    if journal is not None:
        # A resume must continue the exact same plan; a changed plan (new
        # schema, republished files) is never merged into an old prefix.
        require(journal.get("run_id") == state["run_id"], "delivery_journal_run_mismatch")
        require(journal.get("uri") == uri, "delivery_uri_changed")
        require(journal.get("plan_sha256") == plan_sha, "delivery_plan_changed")
    planned = {r["key"]: r for r in rows}
    existing = store.list()
    if existing:
        require(journal is not None, "delivery_prefix_not_empty")
        unknown = set(existing) - set(planned) - {AUDIT, RUN_MANIFEST}
        require(not unknown, "delivery_prefix_has_unknown_objects")
        if RUN_MANIFEST in existing:
            verification = verify_delivery(config, run_dir, uri, store)
            # Also finishes a crash between RUN_MANIFEST upload and status write.
            state = read_json(run_dir / "state.json")
            state["delivery_status"] = "delivered" if verification["passed"] else "verification_failed"
            atomic_json(run_dir / "state.json", state)
            return {"status": "already_delivered", "uri": uri, "passed": verification["passed"],
                    "verification": verification}
        for key in existing:
            if key in planned:
                require(store.head(key) == planned[key]["size"] and store.sha256(key) == planned[key]["sha256"],
                        "delivery_existing_object_mismatch")
    else:
        atomic_json(journal_path, {"uri": uri, "run_id": state["run_id"],
                                   "started_at": (journal or {}).get("started_at", utc_now()), "plan_sha256": plan_sha})
    uploaded = 0
    for r in rows:
        if r["key"] not in existing:
            store.put_new(r["key"], r["local"])
            uploaded += 1
        require(store.head(r["key"]) == r["size"], "delivery_head_size_mismatch")
    audit = lineage_audit(config, run_dir, state)
    for event in sorted((run_dir / "events").glob("*.json")):
        if scan_bytes(event.read_bytes()):
            raise SecretFound([{"file": "events/" + event.name, "rule": "event"}])
    atomic_json(run_dir / "delivery" / "last_attempt.json", {"at": utc_now(), "uploaded": uploaded, "audit": audit})
    result = {"uri": uri, "uploaded_now": uploaded, "objects": len(rows), "lineage_audit": audit}
    if not audit["passed"]:
        # Media stays delivered; overall delivery is not complete and no
        # audit/manifest object is written, so a later attempt can finish it.
        state["delivery_status"] = "incomplete_lineage_pending"
        state["delivery_uri"] = uri
        atomic_json(run_dir / "state.json", state)
        return result | {"status": "incomplete_lineage_pending", "passed": False}
    # RUN_MANIFEST is the commit marker: re-read actual bytes of every object
    # first, a size-only HEAD would miss same-size corruption.
    for r in rows:
        require(store.sha256(r["key"]) == r["sha256"], "delivery_sha256_mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        if AUDIT not in existing:
            store.put_new(AUDIT, _report(Path(tmp) / "audit.json", audit))
        manifest = {"schema_version": "1.0", "run_id": state["run_id"], "delivery_uri": uri,
                    "namespace": state["namespace"], "job_name": state["job_name"],
                    "input_dataset": state["input_dataset"], "output_dataset": state["output_dataset"],
                    "code_sha256": state["code_sha256"], "source_sha256": state["source_sha256"],
                    "dataset_manifest_sha256": state["manifest_sha256"], "purpose": "review",
                    "training_eligible": False, "storage_layer": store.layer, "delivered_at": utc_now(),
                    "files": [{k: r[k] for k in ("key", "size", "sha256")} for r in rows]
                             + [{"key": AUDIT, "size": store.head(AUDIT), "sha256": store.sha256(AUDIT)}]}
        local_manifest = _report(Path(tmp) / "run_manifest.json", manifest)
        manifest_sha = sha256(local_manifest)
        store.put_new(RUN_MANIFEST, local_manifest)
    # Pin the expected manifest digest before verifying, but only flip
    # delivery_status once the independent verification has passed.
    state.update(delivery_status="verifying", delivery_uri=uri, run_manifest_sha256=manifest_sha)
    atomic_json(run_dir / "state.json", state)
    verification = verify_delivery(config, run_dir, uri, store)
    state = read_json(run_dir / "state.json")
    state["delivery_status"] = "delivered" if verification["passed"] else "verification_failed"
    atomic_json(run_dir / "state.json", state)
    status = "delivered" if verification["passed"] else "verification_failed"
    return result | {"status": status, "passed": verification["passed"], "verification": verification}


def verify_delivery(config, run_dir, uri, store=None):
    """Independent check: re-reads the prefix, never trusts delivery_status."""
    run_dir = Path(run_dir)
    state = read_json(run_dir / "state.json")
    result = {"checked_at": utc_now(), "run_id": state["run_id"], "uri": uri, "passed": False}
    try:
        check_contract(state, uri)
        store = store or open_store(uri, config.tos_endpoint, config.tos_region)
        listed = set(store.list())
        require(RUN_MANIFEST in listed, "run_manifest_missing")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            store.get(RUN_MANIFEST, tmp / "run_manifest.json")
            manifest = read_json(tmp / "run_manifest.json")
            if state.get("run_manifest_sha256"):
                require(sha256(tmp / "run_manifest.json") == state["run_manifest_sha256"], "run_manifest_digest_mismatch")
            identity = {"run_id": "run_id", "namespace": "namespace", "job_name": "job_name",
                        "input_dataset": "input_dataset", "output_dataset": "output_dataset",
                        "code_sha256": "code_sha256", "source_sha256": "source_sha256"}
            require(manifest.get("delivery_uri") == uri
                    and all(manifest.get(k) == state.get(v) for k, v in identity.items()),
                    "run_manifest_identity_mismatch")
            # Validate every key before any of them is used as a local path.
            for f in manifest["files"]:
                try:
                    check_key(f["key"])
                except ValueError as exc:
                    raise DataError("run_manifest_unsafe_key") from exc
            require(manifest["training_eligible"] is False and manifest["purpose"] == "review", "training_gate_invalid")
            require(manifest["dataset_manifest_sha256"] == state["manifest_sha256"], "run_manifest_dataset_mismatch")
            require(listed == {f["key"] for f in manifest["files"]} | {RUN_MANIFEST}, "delivery_object_set_mismatch")
            for f in manifest["files"]:
                require(store.head(f["key"]) == f["size"], "delivery_head_size_mismatch")
                require(store.sha256(f["key"]) == f["sha256"], "delivery_sha256_mismatch")
            # Rebuild the published tree from delivered objects and rerun the
            # file verifier (schemas, hashes, frame mapping, arrays, ffprobe).
            data = tmp / "data"
            for f in manifest["files"]:
                if f["key"].startswith("data/"):
                    dest = safe_child(data, f["key"][len("data/"):])
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    store.get(f["key"], dest)
            store.get(AUDIT, tmp / "audit.json")
            audit = read_json(tmp / "audit.json")
            require(audit["passed"] and audit["pending"] == 0 and audit["run_id"] == state["run_id"], "delivery_audit_not_passed")
            files = verify_files(data, config)
            require(files["manifest_sha256"] == state["manifest_sha256"], "delivered_manifest_mismatch")
            findings = [x for f in sorted(tmp.rglob("*")) if f.is_file() for x in scan_file(f, f.relative_to(tmp).as_posix())]
            require(not findings, "secret_scan_failed")
        require(Outbox(run_dir / "outbox", config.endpoint).pending == 0, "lineage_events_pending")
        verify_lineage(state, config.endpoint)
        result.update(passed=True, objects=len(listed), frame_count=files["frame_count"],
                      storage_layer=store.layer, run_manifest_sha256=store.sha256(RUN_MANIFEST))
    except Exception as exc:
        result["error"] = clean_error(exc)
    atomic_json(run_dir / "reports" / "delivery_verification.json", result)
    return result

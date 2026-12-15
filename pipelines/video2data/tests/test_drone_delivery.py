"""Opt-in delivery contract. file:// is a real local backend; Marquez is a
labelled stand-in (verify_lineage patched), not a real lineage check."""
from dataclasses import replace
import json

import pytest

from video2data.common.storage.local import inventory, read_json, sha256
from video2data.common.storage.objects import LocalObjectStore, split_prefix
from video2data.common.storage.secret_scan import scan_bytes
from video2data.tasks import delivery
from video2data.workflows.mine_rosbag_to_dataset.workflow import MineReviewWorkflow
from video2data.tests.test_drone_lineage import config  # noqa: F401  (fixture)


@pytest.fixture
def lineage_ok(monkeypatch):
    calls = []
    monkeypatch.setattr(delivery, "verify_lineage", lambda state, endpoint: calls.append(state["run_id"]) or {"passed": True})
    return calls


def published_run(config):
    flow = MineReviewWorkflow(config)
    state = flow.run()
    assert state["processing_status"] == "succeeded"
    return flow


def clear_outbox(flow):
    # Stand-in for a successful replay: move events as Outbox.drain would.
    box = flow.run_dir / "outbox"
    for p in (box / "pending").glob("*.json"):
        p.rename(box / "sent" / p.name)


def test_contract_and_secret_rules(tmp_path):
    for bad in ("tos://bucket/x", "s3://b/x/", "tos://b/x/?sig=1", "file://host/x/", "tos://b/../x/"):
        with pytest.raises(ValueError): split_prefix(bad)
    assert split_prefix("tos://bucket/out/run/") == ("tos", "bucket", "out/run/")
    assert scan_bytes(b'{"u":"https://b.tos.example/x?X-Tos-Signature=abc"}') == ["signed_url_query"]
    assert scan_bytes(b"AKLT" + b"a" * 30) == ["volc_access_key"]
    assert scan_bytes(b"http://user:pw@host/") == ["url_userinfo"]
    assert scan_bytes(b'{"bundle_sha256":"' + b"a" * 64 + b'"}') == []
    store = LocalObjectStore(tmp_path / "s")
    (tmp_path / "f").write_bytes(b"x")
    store.put_new("a/b", tmp_path / "f")
    with pytest.raises(ValueError, match="refusing_overwrite"): store.put_new("a/b", tmp_path / "f")
    with pytest.raises(ValueError, match="unsafe"): store.put_new("../c", tmp_path / "f")


def test_delivery_blocks_on_pending_then_completes_without_rerender(config, tmp_path, lineage_ok):
    flow = published_run(config)
    assert read_json(flow.run_dir / "state.json")["lineage_status"] == "pending"  # endpoint unreachable
    uri = (tmp_path / "bucket" / flow.run_id).as_uri() + "/"
    with pytest.raises(ValueError, match="leaf"): delivery.deliver(config, flow.run_dir, (tmp_path / "x").as_uri() + "/")
    published = flow.profile.root / "published" / flow.run_id
    before = {r["path"]: (r["sha256"], (published / r["path"]).stat().st_mtime_ns) for r in inventory(published)}
    checkpoints = {p: p.stat().st_mtime_ns for p in (flow.run_dir / "checkpoint").rglob("*") if p.is_file()}
    first = delivery.deliver(config, flow.run_dir, uri)
    assert first["status"] == "incomplete_lineage_pending" and first["passed"] is False
    assert first["lineage_audit"]["pending"] > 0
    store = LocalObjectStore(tmp_path / "bucket" / flow.run_id)
    assert delivery.RUN_MANIFEST not in store.list() and delivery.AUDIT not in store.list()
    assert delivery.verify_delivery(config, flow.run_dir, uri)["passed"] is False
    clear_outbox(flow)
    second = delivery.deliver(config, flow.run_dir, uri)
    assert second["status"] == "delivered" and second["uploaded_now"] == 0 and second["passed"]
    manifest = read_json(store.root / "reports" / "RUN_MANIFEST.json")
    assert manifest["training_eligible"] is False and manifest["run_id"] == flow.run_id
    assert read_json(store.root / "reports" / "LINEAGE_DELIVERY_AUDIT.json")["pending"] == 0
    assert sha256(store.root / "data" / "bev.npz") == sha256(published / "bev.npz")
    from video2data.common.lineage.client import CUSTOM_SCHEMAS, SCHEMAS
    expected_schemas = {"drone-run-v1.json", "drone-dataset-v1.json"} | set(CUSTOM_SCHEMAS.values())
    assert {p.name for p in (store.root / "schemas").iterdir()} == expected_schemas
    for name in expected_schemas:
        assert sha256(store.root / "schemas" / name) == sha256(SCHEMAS / name)
    state = read_json(flow.run_dir / "state.json")
    assert state["delivery_status"] == "delivered" and state["processing_status"] == "succeeded"
    # Delivery is idempotent, never rewrites products, checkpoints or events.
    snapshot = inventory(store.root)
    again = delivery.deliver(config, flow.run_dir, uri)
    assert again["status"] == "already_delivered" and again["verification"]["passed"]
    assert inventory(store.root) == snapshot
    assert {r["path"]: (r["sha256"], (published / r["path"]).stat().st_mtime_ns) for r in inventory(published)} == before
    assert {p: p.stat().st_mtime_ns for p in (flow.run_dir / "checkpoint").rglob("*") if p.is_file()} == checkpoints
    # Terminal run stays terminal: resume does not start a new attempt.
    attempts = state["attempts"]
    assert MineReviewWorkflow(config, flow.run_id).run()["attempts"] == attempts


def test_foreign_or_tampered_prefix_fails_closed(config, tmp_path, lineage_ok):
    flow = published_run(config)
    clear_outbox(flow)
    uri = (tmp_path / "bucket" / flow.run_id).as_uri() + "/"
    root = tmp_path / "bucket" / flow.run_id
    root.mkdir(parents=True)
    (root / "old.mp4").write_bytes(b"unknown old result")
    with pytest.raises(ValueError, match="prefix_not_empty"): delivery.deliver(config, flow.run_dir, uri)
    assert (root / "old.mp4").read_bytes() == b"unknown old result"
    (root / "old.mp4").unlink()
    assert delivery.deliver(config, flow.run_dir, uri)["passed"]
    (root / "data" / "frame_mapping.jsonl").write_bytes(b"{}\n")
    result = delivery.verify_delivery(config, flow.run_dir, uri)
    assert result["passed"] is False and result["error"]["code"] == "delivery_head_size_mismatch"
    extra = tmp_path / "bucket" / flow.run_id / "data" / "extra.txt"
    extra.write_text("x")
    assert delivery.verify_delivery(config, flow.run_dir, uri)["error"]["code"] == "delivery_object_set_mismatch"


def test_partial_upload_resume_checks_existing_hashes(config, tmp_path, lineage_ok, monkeypatch):
    flow = published_run(config)
    clear_outbox(flow)
    uri = (tmp_path / "bucket" / flow.run_id).as_uri() + "/"
    original = LocalObjectStore.put_new
    count = {"n": 0}
    def crash_after_three(self, key, source):
        if count["n"] == 3: raise OSError("simulated_upload_crash")
        count["n"] += 1
        return original(self, key, source)
    monkeypatch.setattr(LocalObjectStore, "put_new", crash_after_three)
    with pytest.raises(OSError): delivery.deliver(config, flow.run_dir, uri)
    monkeypatch.setattr(LocalObjectStore, "put_new", original)
    root = tmp_path / "bucket" / flow.run_id
    partial = sorted(p for p in root.rglob("*") if p.is_file())
    assert len(partial) == 3
    partial[0].write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="existing_object_mismatch"): delivery.deliver(config, flow.run_dir, uri)
    partial[0].unlink()
    result = delivery.deliver(config, flow.run_dir, uri)
    assert result["passed"] and result["uploaded_now"] > 0


def test_secret_in_artifact_blocks_delivery(config, tmp_path, lineage_ok):
    flow = published_run(config)
    clear_outbox(flow)
    published = flow.profile.root / "published" / flow.run_id
    uri = (tmp_path / "bucket" / flow.run_id).as_uri() + "/"
    rows = delivery.plan(read_json(flow.run_dir / "state.json"), published)
    leaked = tmp_path / "leak.json"
    leaked.write_text(json.dumps({"url": "https://x/?X-Amz-Signature=deadbeef"}))
    rows.append({"key": "data/leak.json", "local": str(leaked), "size": 1, "sha256": "0"})
    with pytest.raises(ValueError, match="secret_scan") as info: delivery.scan(rows)
    assert "deadbeef" not in json.dumps(info.value.findings)
    assert not (tmp_path / "bucket").exists()


def delivered(config, tmp_path):
    flow = published_run(config)
    clear_outbox(flow)
    uri = (tmp_path / "bucket" / flow.run_id).as_uri() + "/"
    assert delivery.deliver(config, flow.run_dir, uri)["passed"]
    return flow, uri, tmp_path / "bucket" / flow.run_id


def test_already_delivered_propagates_failure_to_top_level_and_cli(config, tmp_path, lineage_ok, monkeypatch, capsys):
    flow, uri, root = delivered(config, tmp_path)
    (root / "data" / "frame_mapping.jsonl").write_bytes(b"{}\n")
    again = delivery.deliver(config, flow.run_dir, uri)
    assert again["status"] == "already_delivered" and again["passed"] is False
    assert again["verification"]["passed"] is False
    assert read_json(flow.run_dir / "state.json")["delivery_status"] == "verification_failed"
    import yaml
    from video2data import cli
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({k: str(v) if hasattr(v, "as_posix") else v for k, v in vars(config).items()
                                   if k in {"root", "source", "acquisition_complete", "max_frames", "stride", "grid",
                                            "chunk_size", "executor", "endpoint", "ffmpeg"}}))
    for command in ("deliver", "verify-delivery"):
        monkeypatch.setattr("sys.argv", ["x", command, "--config", str(cfg), "--run-id", flow.run_id, "--delivery-uri", uri])
        assert cli.main() == 2
    capsys.readouterr()


def test_same_size_corruption_never_marks_delivered(config, tmp_path, lineage_ok, monkeypatch):
    flow = published_run(config)
    clear_outbox(flow)
    uri = (tmp_path / "bucket" / flow.run_id).as_uri() + "/"
    original = LocalObjectStore.put_new
    def corrupt_same_size(self, key, source):
        original(self, key, source)
        if key == "data/bev.npz":
            p = self.root / key
            data = bytearray(p.read_bytes()); data[-1] ^= 0xFF
            p.chmod(0o644); p.write_bytes(bytes(data))
    monkeypatch.setattr(LocalObjectStore, "put_new", corrupt_same_size)
    with pytest.raises(ValueError, match="delivery_sha256_mismatch"): delivery.deliver(config, flow.run_dir, uri)
    store = LocalObjectStore(tmp_path / "bucket" / flow.run_id)
    assert delivery.RUN_MANIFEST not in store.list()
    assert read_json(flow.run_dir / "state.json").get("delivery_status") != "delivered"


def test_failed_independent_verification_leaves_no_success(config, tmp_path, lineage_ok, monkeypatch):
    flow = published_run(config)
    clear_outbox(flow)
    uri = (tmp_path / "bucket" / flow.run_id).as_uri() + "/"
    real =__import__("video2data.tasks.evaluation", fromlist=["verify_files"]).verify_files
    published = str(flow.profile.root / "published")
    monkeypatch.setattr(delivery, "verify_files",
                        lambda path, cfg, *a, **k: real(path, cfg) if str(path).startswith(published)
                        else (_ for _ in ()).throw(delivery.DataError("forced_readback_failure")))
    result = delivery.deliver(config, flow.run_dir, uri)
    assert result["passed"] is False and result["status"] == "verification_failed"
    assert result["verification"]["error"]["code"] == "forced_readback_failure"
    assert read_json(flow.run_dir / "state.json")["delivery_status"] == "verification_failed"


def test_resume_rejects_changed_plan_or_identity(config, tmp_path, lineage_ok, monkeypatch):
    flow = published_run(config)
    clear_outbox(flow)
    uri = (tmp_path / "bucket" / flow.run_id).as_uri() + "/"
    original = LocalObjectStore.put_new
    def crash(self, key, source):
        raise OSError("simulated_upload_crash")
    monkeypatch.setattr(LocalObjectStore, "put_new", lambda s, k, src: original(s, k, src) if k.startswith("data/b") else crash(s, k, src))
    with pytest.raises(OSError): delivery.deliver(config, flow.run_dir, uri)
    monkeypatch.setattr(LocalObjectStore, "put_new", original)
    journal_path = flow.run_dir / "delivery" / "journal.json"
    journal = read_json(journal_path)
    real_plan = delivery.plan
    monkeypatch.setattr(delivery, "plan", lambda s, p: real_plan(s, p) + [
        {"key": "schemas/drone-new-v2.json", "local": str(journal_path), "size": journal_path.stat().st_size,
         "sha256": sha256(journal_path)}])
    with pytest.raises(ValueError, match="delivery_plan_changed"): delivery.deliver(config, flow.run_dir, uri)
    assert read_json(journal_path) == journal  # not overwritten
    monkeypatch.setattr(delivery, "plan", real_plan)
    from video2data.common.storage.local import atomic_json
    atomic_json(journal_path, journal | {"run_id": "00000000-0000-0000-0000-000000000000"})
    with pytest.raises(ValueError, match="journal_run_mismatch"): delivery.deliver(config, flow.run_dir, uri)
    atomic_json(journal_path, journal | {"uri": "file:///elsewhere/" + flow.run_id + "/"})
    with pytest.raises(ValueError, match="uri_changed"): delivery.deliver(config, flow.run_dir, uri)
    atomic_json(journal_path, journal)
    assert delivery.deliver(config, flow.run_dir, uri)["passed"]


class FakeStore:
    """Object-store double that keeps keys verbatim (like TOS keeps ``//``)."""
    layer = "tos"

    def __init__(self, objects):
        self.objects = objects

    def list(self): return sorted(self.objects)
    def head(self, key): return len(self.objects[key]) if key in self.objects else None
    def sha256(self, key):
        import hashlib; return hashlib.sha256(self.objects[key]).hexdigest()
    def get(self, key, dest):
        from pathlib import Path; Path(dest).write_bytes(self.objects[key])


@pytest.mark.parametrize("bad", ["data//tmp/evil", "data/./x", "data/../x", "data/a\\b", "data/", "/abs"])
def test_verify_rejects_unsafe_manifest_keys_before_download(config, tmp_path, lineage_ok, bad):
    from video2data.common.storage.objects import check_key
    with pytest.raises(ValueError): check_key(bad)
    flow, uri, root = delivered(config, tmp_path)
    objects = {k: (root / k).read_bytes() for k in LocalObjectStore(root).list()}
    manifest = json.loads(objects[delivery.RUN_MANIFEST])
    manifest["files"].append({"key": bad, "size": 1, "sha256": "0" * 64})
    objects[delivery.RUN_MANIFEST] = json.dumps(manifest).encode()
    objects[bad] = b"x"
    state = read_json(flow.run_dir / "state.json")
    state.pop("run_manifest_sha256")
    from video2data.common.storage.local import atomic_json
    atomic_json(flow.run_dir / "state.json", state)
    store = FakeStore(objects)
    gets = []
    real_get = store.get
    store.get = lambda k, d: gets.append(k) or real_get(k, d)
    result = delivery.verify_delivery(config, flow.run_dir, uri, store)
    assert result["passed"] is False and result["error"]["code"] == "run_manifest_unsafe_key"
    assert gets == [delivery.RUN_MANIFEST]  # nothing downloaded after the bad key


@pytest.mark.parametrize("field", ["namespace", "job_name", "input_dataset", "output_dataset", "code_sha256", "source_sha256"])
def test_verify_checks_full_run_identity_and_pinned_digest(config, tmp_path, lineage_ok, field):
    flow, uri, root = delivered(config, tmp_path)
    objects = {k: (root / k).read_bytes() for k in LocalObjectStore(root).list()}
    manifest = json.loads(objects[delivery.RUN_MANIFEST])
    manifest[field] = "forged"
    objects[delivery.RUN_MANIFEST] = json.dumps(manifest).encode()
    result = delivery.verify_delivery(config, flow.run_dir, uri, FakeStore(objects))
    assert result["error"]["code"] == "run_manifest_digest_mismatch"
    state = read_json(flow.run_dir / "state.json")
    state.pop("run_manifest_sha256")
    from video2data.common.storage.local import atomic_json
    atomic_json(flow.run_dir / "state.json", state)
    result = delivery.verify_delivery(config, flow.run_dir, uri, FakeStore(objects))
    assert result["error"]["code"] == "run_manifest_identity_mismatch"


def test_config_delivery_default_off(config):
    assert config.delivery_base_uri is None
    with pytest.raises(ValueError, match="not_configured"): config.delivery_uri("x")
    with pytest.raises(ValueError): replace(config, delivery_base_uri="tos://b/no-slash").validate()
    assert "delivery_base_uri" not in config.parameters()

"""Dispatch validation is not evidence of actual business processing."""
import json
from pathlib import Path
import uuid
from unittest.mock import patch

import pytest

from video2data.unified import prepare_plan, stage_applicability, run_suite


def config(tmp_path):
    source = tmp_path / "original.png"; source.write_bytes(b"unmodified fixture")
    return {"schema_version": "unified-small-poc-1", "root": str(tmp_path / "outputs"),
        "endpoint": "http://127.0.0.1:1", "namespace": "unit_suite_not_business",
        "branches": [{"id": "fixture", "workflow": "image_semantics", "config": {
            "adapter": "image_semantics", "dataset_name": "fixture", "schema_base_url": "http://127.0.0.1/schemas", "inputs": [
                {"role": "image", "path": str(source)}]}}]}


def test_plan_readonly_and_source_specific_contracts(tmp_path):
    c = config(tmp_path); before = list(tmp_path.iterdir())
    plan = prepare_plan(c)
    assert list(tmp_path.iterdir()) == before
    assert plan["branches"][0]["stage_applicability"]["segmentation"]["status"] == "not_applicable"
    assert plan["training_eligible"] is False and plan["downloads"] is False


def test_temporal_sources_are_not_fake_semantic_success():
    for kind in ("video_wm", "rgbd_geometry", "mine_wyl"):
        stages = stage_applicability(kind)
        assert stages["segmentation"]["status"] == "limited"
        assert stages["annotation"]["status"] == "blocked"
        assert stages["training_feedback"]["status"] == "not_implemented"
    assert stage_applicability("image_semantics", "auair")["alignment"]["status"] == "limited"
    assert stage_applicability("image_semantics", "labelme")["alignment"]["status"] == "not_applicable"


@pytest.mark.parametrize("problem", ["id", "adapter", "too_many", "unsafe", "mine_frames"])
def test_invalid_plan_rejected(tmp_path, problem):
    c = config(tmp_path)
    if problem == "id": c["branches"][0]["id"] = "../bad"
    elif problem == "adapter": c["branches"][0]["workflow"] = "video_wm"
    elif problem == "too_many": c["branches"][0]["config"]["inputs"] *= 17
    elif problem == "unsafe": c["root"] = "/diff/workspace"
    elif problem == "mine_frames": c["branches"] = [{"id": "mine", "workflow": "mine_wyl", "config": {"source": c["branches"][0]["config"]["inputs"][0]["path"], "max_frames": 3}}]
    with pytest.raises(ValueError): prepare_plan(c)


def test_only_known_branches(tmp_path):
    c = config(tmp_path)
    with pytest.raises(ValueError): prepare_plan(c, only=["not_registered"])
    assert len(prepare_plan(c, only=["fixture"])["branches"]) == 1


def test_branch_failure_isolated_without_fake_training(tmp_path):
    plan = prepare_plan(config(tmp_path))
    plan["branches"] *= 2
    plan["branches"][1] = dict(plan["branches"][1], id="fixture_b")
    calls = []
    def fail(row, suite):
        calls.append(row["id"])
        raise ValueError("fixture_error")
    with patch("video2data.common.lineage.client.Outbox.drain", return_value={"pending": 0}), patch("video2data.common.lineage.client.requests.post"):
        result = run_suite(plan, runner=fail)
    assert calls == ["fixture", "fixture_b"]
    assert result["processing_passed"] is False and result["training_eligible"] is False
    assert all(row["status"] == "failed" and "run_id" not in row for row in result["branches"])
    assert (Path(plan["root"]) / "runs" / result["run_id"] / "suite_manifest.json").is_file()


def test_suite_media_root_has_native_parent_and_frozen_dispatcher(tmp_path):
    from video2data.unified import _media_workflow
    plan = prepare_plan(config(tmp_path)); row = plan["branches"][0]
    wf = _media_workflow(row["config"], {"run_id": str(uuid.uuid4()), "namespace": "suite_ns"})
    s = wf.state_for("image_semantics.workflow", "fixture")
    assert s["parent_job"] == {"namespace": "suite_ns", "name": "unified_small_poc.workflow"}
    assert any(r["path"] == "video2data/unified.py" for r in wf.code_files)
    child = wf.state_for("image_semantics.acquisition", "fixture", parent=wf.run_id)
    assert child["parent_job"]["name"] == "image_semantics.workflow"

"""端到端薄编排与 CLI：调用次序、失败语义与纯整理边界。"""
import json
import shutil
from pathlib import Path

import pytest

from video2data.common.storage.local import atomic_json, canonical, read_json, sha256
from video2data.tests.wam_fixtures import add_outputs, build, derivation_config, make_bundle

RUN_ID = "11111111-1111-1111-1111-111111111111"


def mutate_index(root, relative, mutator):
    path = root / relative
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    mutator(rows)
    path.write_bytes(b"".join(canonical(row) + b"\n" for row in rows))
    manifest = read_json(root / "dataset/manifest.json")
    for row in manifest["files"]:
        if row["path"] == relative:
            row["size"] = path.stat().st_size
            row["sha256"] = sha256(path)
    (root / "dataset/manifest.json").write_bytes(canonical(manifest) + b"\n")


def runtime_config(tmp_path):
    return {"root": str(tmp_path / "processing")}


def good_verification():
    return {"cpu_processing_passed": True, "blocked_stages": [],
            "model_verification": {"passed": True},
            "semantic_verification": {"passed": True}}


def fake_workflow(monkeypatch, tmp_path, verification=None):
    from video2data.workflows.web_video_to_dataset import dataset_bundle

    calls = []

    class FakeWorkflow:
        def __init__(self, config):
            calls.append("workflow")
            self.id = RUN_ID
            self.run = tmp_path / "processing" / "runs" / self.id
            self.run.mkdir(parents=True, exist_ok=True)
            published = tmp_path / "processing" / "published" / "review_fixture"
            published.mkdir(parents=True, exist_ok=True)
            atomic_json(self.run / "publication.json", {
                "dataset_version": "review_fixture", "published_path": str(published)})

        def execute(self):
            calls.append("execute")
            return verification or good_verification()

    monkeypatch.setattr(dataset_bundle, "Workflow", FakeWorkflow)
    return calls


def fake_build(monkeypatch, tmp_path, calls, annotate_ok=True):
    from video2data.workflows.web_video_to_dataset import dataset_bundle

    def build_wam_dataset(review_dir, config, output_root, require_eligible=False):
        action = config["action"]
        calls.append("build:" + action)
        assert require_eligible is False
        derivation_id = "wam_build" if action == "build" else "wam_annotate"
        derived = tmp_path / "processing" / "derived" / "wam" / derivation_id
        derived.mkdir(parents=True, exist_ok=True)
        return {"ok": annotate_ok if action == "annotate" else True,
                "derivation_id": derivation_id, "derived_dir": str(derived)}

    monkeypatch.setattr(dataset_bundle, "build_wam_dataset", build_wam_dataset)


def fake_export(monkeypatch, tmp_path, calls, fail=False):
    from video2data.workflows.web_video_to_dataset import dataset_bundle

    def export_candidate_bundle(review_dir, derived_dir, output_root):
        calls.append("export")
        calls.append(("export_derived", Path(derived_dir).name, str(review_dir)))
        if fail:
            raise ValueError("candidate_bundle_corrupt: fixture")
        return {"ok": True, "bundle_id": "candidate_fixture",
                "bundle_dir": str(Path(output_root) / "candidate_bundles" / "candidate_fixture"),
                "schema_version": "zerofoundry-candidate-bundle-v1",
                "training_release_created": False, "counts": {"samples": 1},
                "missing": [{"kind": "caption", "reason": "caption_missing"}]}

    monkeypatch.setattr(dataset_bundle, "export_candidate_bundle", export_candidate_bundle)


def test_pipeline_packages_latest_successful_derivation(tmp_path, monkeypatch):
    from video2data.workflows.web_video_to_dataset import dataset_bundle

    calls = fake_workflow(monkeypatch, tmp_path)
    fake_build(monkeypatch, tmp_path, calls)
    fake_export(monkeypatch, tmp_path, calls)

    config = derivation_config(annotation={"model": {"model": "fake", "revision": "r1"}})
    result = dataset_bundle.prepare_video_dataset_bundle(
        runtime_config(tmp_path), config, tmp_path / "candidates")

    assert result["ok"] is True
    assert result["run_id"] == RUN_ID
    assert result["dataset_version"] == "review_fixture"
    assert result["derivation_id"] == "wam_annotate"
    assert result["candidate_bundle_dir"].endswith("candidate_fixture")
    assert result["training_release_created"] is False
    assert calls[:5] == ["workflow", "execute", "build:build", "build:annotate", "export"]
    export_call = next(call for call in calls if isinstance(call, tuple))
    assert export_call[1] == "wam_annotate"

    calls.clear()
    result = dataset_bundle.prepare_video_dataset_bundle(
        runtime_config(tmp_path), derivation_config(), tmp_path / "candidates2")
    assert result["derivation_id"] == "wam_build"
    assert "build:annotate" not in calls
    assert calls[:4] == ["workflow", "execute", "build:build", "export"]


@pytest.mark.parametrize("verification", [
    {"cpu_processing_passed": False, "blocked_stages": [],
     "model_verification": {"passed": True}},
    {"cpu_processing_passed": True, "blocked_stages": ["vipe"],
     "model_verification": {"passed": True}},
    {"cpu_processing_passed": True, "blocked_stages": [],
     "model_verification": {"passed": False}},
])
def test_pipeline_failure_does_not_publish_complete_bundle(tmp_path, monkeypatch, verification):
    from video2data.workflows.web_video_to_dataset import dataset_bundle

    calls = fake_workflow(monkeypatch, tmp_path, verification=verification)
    fake_build(monkeypatch, tmp_path, calls)
    fake_export(monkeypatch, tmp_path, calls)
    with pytest.raises(ValueError, match="workflow_required_stages_incomplete"):
        dataset_bundle.prepare_video_dataset_bundle(
            runtime_config(tmp_path),
            derivation_config(annotation={"model": {"model": "fake"}}),
            tmp_path / "candidates")
    assert not any(call == "export" or isinstance(call, tuple) for call in calls)


def test_annotate_and_exporter_failures_are_not_published(tmp_path, monkeypatch):
    from video2data.workflows.web_video_to_dataset import dataset_bundle

    calls = fake_workflow(monkeypatch, tmp_path)
    fake_build(monkeypatch, tmp_path, calls, annotate_ok=False)
    fake_export(monkeypatch, tmp_path, calls)
    with pytest.raises(ValueError, match="derivation_annotation_failed"):
        dataset_bundle.prepare_video_dataset_bundle(
            runtime_config(tmp_path),
            derivation_config(annotation={"model": {"model": "fake"}}),
            tmp_path / "candidates")
    assert not any(call == "export" or isinstance(call, tuple) for call in calls)

    calls = fake_workflow(monkeypatch, tmp_path)
    fake_build(monkeypatch, tmp_path, calls)
    fake_export(monkeypatch, tmp_path, calls, fail=True)
    with pytest.raises(ValueError, match="candidate_bundle_corrupt"):
        dataset_bundle.prepare_video_dataset_bundle(
            runtime_config(tmp_path), derivation_config(), tmp_path / "candidates")


def test_uncertain_semantics_and_pending_review_still_allow_candidates(tmp_path, monkeypatch):
    from video2data.workflows.web_video_to_dataset import dataset_bundle

    verification = good_verification()
    verification["semantic_verification"] = {"passed": False, "status": "uncertain"}
    verification["human_review_status"] = "pending"
    calls = fake_workflow(monkeypatch, tmp_path, verification=verification)
    fake_build(monkeypatch, tmp_path, calls)
    fake_export(monkeypatch, tmp_path, calls)

    result = dataset_bundle.prepare_video_dataset_bundle(
        runtime_config(tmp_path), derivation_config(), tmp_path / "candidates")

    assert result["ok"] is True
    assert result["training_release_created"] is False
    assert "review" not in calls and "publish_revision" not in calls
    assert "build:export" not in calls
    assert result["missing"] == [{"kind": "caption", "reason": "caption_missing"}]


def test_candidate_output_must_be_separate_from_processing_root(tmp_path, monkeypatch):
    from video2data.workflows.web_video_to_dataset import dataset_bundle

    fake_workflow(monkeypatch, tmp_path)
    processing = Path(runtime_config(tmp_path)["root"])
    for output in (processing, processing / "candidate_bundles", tmp_path):
        with pytest.raises(ValueError, match="candidate_output_overlaps_processing_root"):
            dataset_bundle.prepare_video_dataset_bundle(
                runtime_config(tmp_path), derivation_config(), output)


def test_run_cli_reports_failure_and_success(tmp_path, monkeypatch, capsys):
    from video2data.scripts.pipeline import run_video_dataset as cli

    runtime = tmp_path / "runtime.json"
    derivation = tmp_path / "derivation.json"
    runtime.write_text("{}")
    derivation.write_text("{}")
    output = tmp_path / "candidates"

    monkeypatch.setattr(cli, "prepare_video_dataset_bundle",
                        lambda *args: {"ok": True, "run_id": RUN_ID,
                                       "dataset_version": "review_fixture",
                                       "derivation_id": "wam_build",
                                       "candidate_bundle_dir": str(output),
                                       "training_release_created": False})
    code = cli.main(["--runtime-config", str(runtime), "--derivation-config",
                     str(derivation), "--output-root", str(output)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["training_release_created"] is False

    def failing(*args):
        raise ValueError("workflow_required_stages_incomplete")

    monkeypatch.setattr(cli, "prepare_video_dataset_bundle", failing)
    code = cli.main(["--runtime-config", str(runtime), "--derivation-config",
                     str(derivation), "--output-root", str(output)])
    assert code == 2
    assert "workflow_required_stages_incomplete" in \
        json.loads(capsys.readouterr().out.strip())["error"]


def test_verify_cli_rejects_semantic_mismatch(tmp_path, capsys):
    from video2data.scripts.pipeline.export_dataset_bundle import main

    bundle, sample_id = make_bundle(tmp_path)
    add_outputs(bundle, caption="街道与路口。")
    built = build(bundle, tmp_path / "derived_root", derivation_config())
    code = main(["export", "--review-dir", str(bundle), "--derived-dir",
                 str(Path(built["derived_dir"])), "--output-root",
                 str(tmp_path / "candidates")])
    assert code == 0
    bundle_dir = Path(json.loads(capsys.readouterr().out.strip())["bundle_dir"])

    labels_case = tmp_path / "labels_case"
    shutil.copytree(bundle_dir, labels_case)
    mutate_index(labels_case, "dataset/indexes/wam_windows.jsonl",
                 lambda rows: rows[0]["labels"].update(
                     row_indices=rows[0]["labels"]["row_indices"][:1]))
    code = main(["verify", "--bundle-dir", str(labels_case)])
    assert code == 1
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["passed"] is False
    assert any(error.startswith("label_rows_incomplete:")
               for error in payload["errors"]), payload["errors"]

    goal_case = tmp_path / "goal_case"
    shutil.copytree(bundle_dir, goal_case)

    def change(rows):
        task = rows[0]
        goal = task["observations"][1]["goal"]
        goal["goal_camera"] = [goal["goal_camera"][0] + 100.0,
                               goal["goal_camera"][1], goal["goal_camera"][2]]
        task["goals"][1] = goal

    mutate_index(goal_case, "dataset/indexes/vla_tasks.jsonl", change)
    code = main(["verify", "--bundle-dir", str(goal_case)])
    assert code == 1
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["passed"] is False
    assert any(error.startswith("goal_value_mismatch:") and "goal_camera" in error
               for error in payload["errors"]), payload["errors"]


def test_export_cli_uses_existing_artifacts_without_inference(tmp_path, monkeypatch, capsys):
    bundle, sample_id = make_bundle(tmp_path)
    add_outputs(bundle, caption="街道与路口。")
    built = build(bundle, tmp_path / "derived_root", derivation_config())
    derived = Path(built["derived_dir"])

    def forbidden(*args, **kwargs):
        raise AssertionError("inference must not run for a pure export")

    from video2data.workflows.web_video_to_dataset import workflow as workflow_module
    monkeypatch.setattr(workflow_module.Workflow, "execute", forbidden)
    from video2data.tasks.annotation.task_annotate import navigation_goal
    monkeypatch.setattr(navigation_goal, "annotate_navigation_tasks", forbidden)
    monkeypatch.setattr(navigation_goal, "SharedModelClient", forbidden)

    from video2data.scripts.pipeline.export_dataset_bundle import main
    code = main(["export", "--review-dir", str(bundle), "--derived-dir", str(derived),
                 "--output-root", str(tmp_path / "candidates")])
    assert code == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["ok"] is True
    assert payload["training_release_created"] is False
    bundle_dir = Path(payload["bundle_dir"])

    code = main(["verify", "--bundle-dir", str(bundle_dir)])
    assert code == 0
    assert json.loads(capsys.readouterr().out.strip())["passed"] is True

    (bundle_dir / "README.md").write_bytes((bundle_dir / "README.md").read_bytes() + b"x")
    code = main(["verify", "--bundle-dir", str(bundle_dir)])
    assert code == 1
    assert json.loads(capsys.readouterr().out.strip())["passed"] is False

    code = main(["export", "--review-dir", str(tmp_path / "missing"),
                 "--derived-dir", str(derived), "--output-root", str(tmp_path / "other")])
    assert code == 2
    assert "error" in json.loads(capsys.readouterr().out.strip())

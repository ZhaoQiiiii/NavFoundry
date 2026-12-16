import copy
import json
import uuid
import pytest
from video2data.shared.contracts import TaskContext, TaskResult, reject_embedded_secrets
from video2data.shared.base import CATEGORIES, Operator, OperatorRegistry
from video2data.core.stages.registry import REGISTRY, VIDEO_ORDER, validate_video_order
from video2data.core.framework.config import load_profile, describe


def test_video_framework_validates_core_order():
    from video2data.core.stages.registry import VIDEO_ORDER, validate_video_order

    validate_video_order(VIDEO_ORDER)
    with pytest.raises(ValueError):
        validate_video_order(VIDEO_ORDER + ("caption",))


def test_contract_separates_success_and_admission():
    ctx=TaskContext(str(uuid.uuid4()),"test","a"*64,"b"*64)
    result=TaskResult("quality","processing",ctx,"succeeded",("input",),("output",))
    assert result.to_dict()["quality_status"]=="needs_review"
    assert not result.training_eligible
    with pytest.raises(ValueError):TaskResult("q","processing",ctx,"failed")
    with pytest.raises(ValueError):TaskResult("q","processing",ctx,"succeeded")
    with pytest.raises(ValueError):TaskResult("q","processing",ctx,"blocked",error_code="gpu",training_eligible=True)


def test_registry_requires_real_implementation():
    assert {r["category"] for r in REGISTRY.describe()} <= set(CATEGORIES)
    with pytest.raises(ValueError,match="unknown_operator"):REGISTRY.get("action_align")
    with pytest.raises(ValueError,match="unknown_operator"):REGISTRY.get("os:system")
    with pytest.raises(ValueError):OperatorRegistry([Operator("x","wrong","os:system")])
    placeholder = OperatorRegistry([Operator("x","processing","",availability="not_implemented")])
    with pytest.raises(ValueError,match="not_implemented"):placeholder.invoke("x")


def test_profile_freezes_order_and_disallows_imports(tmp_path):
    runtime=tmp_path/"run.json";runtime.write_text('{"gpu_enabled":false}')
    path=tmp_path/"profile.yaml"
    profile={"schema_version":"workflow-profile-1","workflow":"video_to_review","runtime_config":"run.json"}
    path.write_text(json.dumps(profile))
    loaded, resolved, config=load_profile(path)
    assert resolved==runtime
    assert all(s["execution"]=="not_executed" for s in describe(loaded,config)["stages"])
    with pytest.raises(ValueError):validate_video_order(list(reversed(VIDEO_ORDER)))
    profile["python_module"]="os";path.write_text(json.dumps(profile))
    with pytest.raises(ValueError):load_profile(path)


@pytest.mark.parametrize("key",["api_key","authorization","password","access_token"])
def test_literal_secrets_rejected(key):
    with pytest.raises(ValueError):reject_embedded_secrets({"model":{key:"do-not-persist"}})
    reject_embedded_secrets({"api_key_env":"PIPELINE_MODEL_API_KEY"})


def test_complete_flag_rejects_before_side_effects(tmp_path, monkeypatch):
    from video2data.core.framework import __main__ as cli
    runtime=tmp_path/"run.json";runtime.write_text('{"gpu_enabled":false}')
    profile=tmp_path/"profile.json"
    profile.write_text(json.dumps({"schema_version":"workflow-profile-1","workflow":"video_to_review","runtime_config":"run.json"}))
    def unexpected(*args, **kwargs):
        pytest.fail("invalid acceptance option must not start a process")
    monkeypatch.setattr(cli.subprocess,"run",unexpected)
    with pytest.raises(SystemExit) as exc:
        cli.main(["run","--profile",str(profile),"--stop-after","quality","--require-complete"])
    assert exc.value.code==2


def test_require_complete_uses_sequence_verification(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from video2data.shared.storage.local import atomic_json
    from video2data.core.framework import __main__ as cli
    from video2data.core.verify import video as verifier

    rid = "11111111-1111-1111-1111-111111111111"
    root = tmp_path / "runroot"
    run = root / "runs" / rid
    run.mkdir(parents=True)
    runtime = tmp_path / "run.json"
    runtime.write_text(json.dumps({"root": str(root), "gpu_enabled": False}))
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "schema_version": "workflow-profile-1",
        "workflow": "video_to_review", "runtime_config": "run.json"}))
    atomic_json(run / "identity.json", {"publication_mode": "sequence"})
    atomic_json(run / "config.json", {"inputs": []})
    atomic_json(run / "results.json", [])
    monkeypatch.setattr(cli.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0))
    monkeypatch.setattr(verifier, "sequence_run_verification",
                        lambda *a, **k: {"processing_complete": True})
    assert cli.main(["verify", "--profile", str(profile),
                     "--run-id", rid, "--require-complete"]) == 0


@pytest.mark.parametrize("complete, expected", [(True,0),(False,2)])
def test_complete_flag_uses_sequence_verification(tmp_path, monkeypatch, complete, expected):
    from types import SimpleNamespace
    from video2data.core.framework import __main__ as cli
    from video2data.core.verify import video as verifier
    runtime=tmp_path/"run.json";runtime.write_text(json.dumps({"root":str(tmp_path),"gpu_enabled":False}))
    profile=tmp_path/"profile.json"
    profile.write_text(json.dumps({"schema_version":"workflow-profile-1","workflow":"video_to_review","runtime_config":"run.json"}))
    monkeypatch.setattr(cli.subprocess,"run",lambda *a,**kw:SimpleNamespace(returncode=0))
    rid=str(uuid.uuid4())
    run = tmp_path/"runs"/rid
    run.mkdir(parents=True)
    (run/"config.json").write_text("{}")
    seen=[]
    def sequence_verify(run_dir, rows, config):
        seen.append((run_dir,rows,config));return {"processing_complete":complete}
    monkeypatch.setattr(verifier,"sequence_run_verification",sequence_verify)
    assert cli.main(["verify","--profile",str(profile),"--run-id",rid,"--require-complete"])==expected
    assert len(seen)==1 and seen[0][0]==tmp_path/"runs"/rid

def test_project_config_requires_matching_workflow_flags():
    from video2data.core.framework import __main__ as cli
    for argv in (
            ["plan", "--profile", "p", "--config", "c",
             "--workflow", "video_to_review"],
            ["plan", "--config", "c"],
            ["plan", "--profile", "p", "--workflow", "video_to_review"]):
        with pytest.raises(SystemExit) as error:
            cli.main(argv)
        assert error.value.code == 2


def test_unified_project_plan_uses_registry_order_without_subprocess(
        tmp_path, monkeypatch, capsys):
    import yaml
    from video2data.core.framework import __main__ as cli
    from video2data.tests.test_run_config import with_sections, valid_config
    config = with_sections(valid_config())
    config["common"]["run"]["work_root"] = str(tmp_path / "work")
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    monkeypatch.setattr(cli.subprocess, "run",
                        lambda *args, **kwargs: pytest.fail(
                            "plan must not start a subprocess"))
    assert cli.main(["plan", "--config", str(path),
                     "--workflow", "video_to_review"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["workflow"] == "video_to_review"
    assert [stage["name"] for stage in result["stages"]] == list(VIDEO_ORDER)
    assert not (tmp_path / "work/framework_configs").exists()


def test_moved_stage_targets_are_importable():
    from importlib import import_module
    from video2data.core.stages.registry import REGISTRY
    for name in ("register", "quality", "analysis", "vipe", "sequence_export", "verify"):
        module, _, attribute = REGISTRY.get(name).target.partition(":")
        assert hasattr(import_module(module), attribute), name

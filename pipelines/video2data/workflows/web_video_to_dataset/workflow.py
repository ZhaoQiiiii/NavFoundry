"""视频主工作流：把七类 tasks 接成一条可恢复、可追溯的处理线。

建议先读 operations() 看数据流，再读 item()/stage() 看缓存和血缘，
最后读 freeze()/finalize() 看发布与验收。算法实现均通过 REGISTRY 调用。
rows 中一条记录代表一个输入样本，各阶段把结果追加在 register/quality/... 字段。
阶段执行成功只表示程序执行完，不代表样本质量合格、人工审核通过或可训练。
"""
import io

import json


import re

import shutil

import uuid

import zipfile

import platform

import importlib.metadata

import subprocess

import contextlib

from pathlib import Path

from video2data.common.lineage.client import Outbox, make_event
from video2data.common.lineage.naming import dataset_name, job_name

from video2data.common.storage.local import atomic_bytes, atomic_json, check_files, digest, inventory, locked, read_json, sha256


from video2data.tasks.alignment.camera_pose_estimate import shared as models
from video2data.tasks.annotation.vlm_caption import local_endpoint

from video2data.deploy.models.gpu_runtime import qwen_service
from video2data.deploy.models.pi3_runtime import pi3_service
from video2data.common.core.base_workflow import BaseWorkflow
from video2data.common.utils.timing import recorded_run, timed, span

from video2data.common.contracts import TaskContext, TaskResult, reject_embedded_secrets

from video2data.tasks.registry import REGISTRY, VIDEO_ORDER
from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
    STAGE_ORDER,
)
from video2data.publication import load_publication, trace, review, publish_revision
from video2data.tasks.evaluation.manifest_validate.video import (
    independent_model_check,
    validate_quality_refinement,
)
from video2data.tasks.evaluation.manifest_validate.sequence_bundle import (
    verify_sequence_dataset,
)
from video2data.tasks.evaluation.multimodal_consistency import verify_screening
from video2data.tasks.acquisition.synthetic.model_video_ingest import register
from video2data.tasks.conversion.dataset_export import publish
from .stages import STAGES

__all__=['Workflow','STAGES','register','publish','review','trace','verify','load_publication',
         'publish_revision','independent_model_check','snapshot','validate_config','validate_generation_origin',
         'sequence_run_verification']


from video2data.tasks.evaluation.manifest_validate.video import verify


def sequence_run_verification(run, rows, config):
    """Verify a sequence run from its raw artifacts, never from publication state."""
    run = Path(run)
    errors = []
    readable = [row for row in rows
                if (row.get("quality") or {}).get("readable")]
    cpu_passed = all(
        (row.get("register") or {}).get("execution") == "succeeded"
        and (row.get("quality") or {}).get("execution") == "succeeded"
        and (not (row.get("quality") or {}).get("readable")
             or (row.get("segments") or {}).get("execution") == "succeeded")
        for row in rows)
    blocked, failed = [], []
    for name in STAGE_ORDER:
        if name in {"duplicates", "publish"}:
            continue
        executions = [row.get(name) for row in rows
                      if isinstance(row.get(name), dict)]
        if any(value.get("execution") == "blocked" for value in executions):
            blocked.append(name)
        if any(value.get("execution") == "failed" for value in executions):
            failed.append(name)
    for row in rows:
        try:
            validate_quality_refinement(row)
        except (TypeError, ValueError) as error:
            errors.append("quality_refinement: " + str(error))
    try:
        model = independent_model_check(run, rows)
    except (AttributeError, KeyError, OSError, StopIteration,
            TypeError, ValueError) as error:
        model = {"passed": False, "errors": [str(error)],
                 "scope": "runtime_and_structure_not_semantic_accuracy"}
    expected = model.get("qwen_expected", 0)
    complete = (
        expected > 0
        and model.get("qwen_called") == expected
        and model.get("qwen_parsed") == expected
        and model.get("vipe_attempted") == model.get("vipe_expected", 0)
        and (model.get("vipe_expected", 0) == 0
             or model.get("vipe_valid") == model.get("vipe_expected")))
    model["passed"] = bool(model.get("passed")) and complete
    if not readable:
        errors.append("no_readable_video")
    if expected == 0:
        errors.append("model_evidence_missing")
    semantic = None
    if any("semantic_gate" in row for row in rows):
        try:
            semantic = verify_screening(run, rows, config)
        except (AttributeError, KeyError, OSError, StopIteration,
                TypeError, ValueError) as error:
            semantic = {"passed": False, "errors": [str(error)]}
        if semantic.get("checked_segments", 0) == 0 and expected > 0:
            semantic["passed"] = False
            errors.append("semantic_screening_missing")
    else:
        errors.append("semantic_screening_missing")
    passed = bool(cpu_passed and not blocked and not failed
                  and model.get("passed")
                  and semantic is not None and semantic.get("passed")
                  and not errors)
    return {
        "cpu_processing_passed": bool(cpu_passed),
        "blocked_stages": blocked,
        "failed_stages": failed,
        "model_verification": model,
        "semantic_verification": semantic,
        "errors": errors,
        "passed": passed,
        "processing_complete": passed,
    }

def snapshot():
    """保存本次真正使用的代码文件与摘要。
    注释也属于源码，因此改过代码后要新建 Run，不能让旧运行悄悄换实现。
    """
    base = Path(__file__).resolve().parents[3]
    paths = [p for directory in ("video2data",)
             for p in (base/directory).rglob("*") if p.is_file() and p.suffix in {".py", ".html", ".json", ".yaml"}
             and "__pycache__" not in p.parts and not p.name.startswith("test_") and not p.name.endswith(".local.json")]
    records, buff = [], io.BytesIO()
    with zipfile.ZipFile(buff, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            record = dict(path=path.relative_to(base).as_posix(), sha256=sha256(path))
            archive.writestr(zipfile.ZipInfo(record["path"], (2020,1,1,0,0,0)), path.read_bytes())
            records.append(record)
    return records, buff.getvalue()


def validate_config(config):
    reject_embedded_secrets(config)
    root = Path(config["root"])
    if not root.is_absolute() or root.resolve() in {Path("/"), Path.home()}:
        raise ValueError("unsafe_processing_root")
    limit = config.get('batch_limit', 16)
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError('invalid_batch_limit')
    if config.get('lineage_naming') not in {None, 'zh_v1', 'zh_v2'}:
        raise ValueError('unknown_lineage_naming')
    if type(config.get('annotation_workers',1)) is not int or not 1<=config.get('annotation_workers',1)<=2:
        raise ValueError('annotation_workers_must_be_1_or_2')
    if type(config["gpu_enabled"]) is not bool or not 1 <= len(config["inputs"]) <= limit:
        raise ValueError("invalid_scope")
    backend=config.get('trajectory',{}).get('backend','vipe')
    if backend not in {'vipe','pi3','pi3x'}:raise ValueError('unknown_camera_pose_backend')
    if backend!='vipe':
        from video2data.tasks.alignment.camera_pose_estimate.pi3 import validate_config as validate_pi3
        validate_pi3(config['pi3'])
    if config["qwen"].get("mode") == "shared":
        from video2data.common.inference import validate_shared_model
        validate_shared_model(config["qwen"])
    else:
        local_endpoint(config["qwen"]["endpoint"])
    seen = set()
    for row in config["inputs"]:
        sid = row["sample_id"]
        if not re.fullmatch(r"[a-z0-9_]{1,120}", sid) or sid in seen:
            raise ValueError("invalid_sample_id")
        seen.add(sid)
        for entry in [row] + row.get("sidecars", []):
            p = Path(entry["path"])
            if not p.is_absolute() or p.is_symlink() or p.resolve().is_relative_to(root.resolve()):
                raise ValueError("unsafe_input_path")
            if not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
                raise ValueError("invalid_sha256")
    validate_generation_origin(config)
    return config


def validate_generation_origin(config):
    upstream=config.get('upstream',{})
    if upstream.get('kind')!='nav_generation':return None
    path=Path(upstream['manifest_path'])
    actual=sha256(path)
    if actual!=upstream['manifest_sha256'] or upstream['dataset_version']!='generated_'+actual:
        raise ValueError('generation_manifest_hash_mismatch')
    payload=read_json(path)
    from video2data.common.contracts.manifest import validate_manifest
    validate_manifest('generation',payload)
    if payload['namespace']!=config['namespace'] or upstream['namespace']!=config['namespace'] or payload['producer_run_id']!=upstream['run_id']:
        raise ValueError('generation_namespace_or_run_mismatch')
    if sorted(payload['inputs'],key=lambda r:r['sample_id'])!=sorted(config['inputs'],key=lambda r:r['sample_id']):
        raise ValueError('generation_input_manifest_mismatch')
    check_files(Path(payload['work_root']),payload['files'])
    return payload


class Workflow(BaseWorkflow):
    def __init__(self, config, run_id=None, publish_legacy=True):
        super().__init__('video_to_review', config)
        self.config = validate_config(config)
        self.root = Path(config["root"])
        self.id = str(uuid.UUID(run_id)) if run_id else str(uuid.uuid4())
        self.run = self.root / "runs" / self.id
        self.publish_legacy = bool(publish_legacy)
        self.code_files, self.code_zip = snapshot()
        self.code_hash = digest(self.code_files)
        self.config_hash = digest(config)
        self.box = Outbox(self.run / "outbox", config["lineage_endpoint"])
        self.history = []

    @property
    def publication_mode(self):
        return "legacy" if getattr(self, "publish_legacy", True) else "sequence"

    def run_tasks(self, stop_after=None):
        return self.execute(stop_after)

    def task_contract(self, name, run_id, execution, inputs, outputs=(), error_code=None):
        op = REGISTRY.get(name)
        return TaskResult(name, op.category, TaskContext(run_id, self.config["namespace"], self.code_hash, self.config_hash),
            execution, (inputs,), tuple(outputs), error_code=error_code).to_dict()

    def state(self, stage, run_id, input_dataset, parent=True):
        return dict(run_id=run_id, batch_id="video-curation-v1", namespace=self.config["namespace"],
            job_name=job_name(self.config,stage), stage=stage, input_dataset=dataset_name(self.config,input_dataset),
            code_sha256=self.code_hash, parameters=self.config["parameters"] | {"models": {"qwen":self.config["qwen"], "trajectory_backend":self.config.get('trajectory',{}).get('backend','vipe'),"vipe":self.config.get("vipe"),"pi3":self.config.get("pi3")}},
            processing_status="running", training_eligible=False,
            parent_run_id=self.id if parent else None,
            **({"parent_job":{"namespace":self.config["namespace"], "name":job_name(self.config,'workflow')}} if parent else {}))

    @timed('lineage.event_to_outbox')
    def emit(self, state, kind, output=None):
        for part in ("pending", "sent"):
            for path in (self.box.root / part).glob("*.json"):
                old = read_json(path)
                if old["run"]["runId"] == state["run_id"] and old["eventType"] == kind:
                    return  # Reuse the durable event, including its original timestamp.
        self.box.enqueue(make_event(state, kind, dataset_name(self.config,output) if output else None))

    @timed('sample.execute', kind='sample', argument='row')
    def item(self, row, name, dependency, function):
        """运行“一个样本的一个算子”，并管理它的 checkpoint。
        缓存键包含来源、上游结果、参数和代码摘要；复用前重算产物哈希。
        失败结果保留原因，不能仅因文件存在就跳过，也不会覆盖已发布文件。
        """
        key = digest([row["source"], name, dependency, self.config_hash, self.code_hash])
        cache = self.run / "checkpoint" / row["sample_id"] / (name+".json")
        if cache.exists():
            saved = read_json(cache)
            if saved["key"] == key:
                try:
                    with span('checkpoint.validate_reuse'):
                        check_files(self.run, saved["files"])
                    if saved["result"]["execution"] not in {"failed", "blocked"}:
                        return saved["result"]
                except (OSError, ValueError):
                    pass
        relative = f"artifacts/{row['sample_id']}/{name}/{uuid.uuid4()}"
        folder = self.run / relative
        folder.mkdir(parents=True)
        try:
            result = function(folder)
        except Exception as exc:
            # Safe, structured codes only; arbitrary service exceptions may include credentials.
            reason = str(exc) if isinstance(exc, ValueError) and re.fullmatch(r"[a-z_]{1,90}", str(exc)) else type(exc).__name__
            result = dict(execution="failed", status="needs_review", reason=reason)
        result["artifact_dir"] = relative
        with span('checkpoint.hash_and_persist'):
            files = [{**r, "path": relative+"/"+r["path"]} for r in inventory(folder)]
            atomic_json(cache, dict(key=key, result=result, files=files))
        return result

    @timed('stage.execute', kind='stage', argument='name')
    def stage(self, name, previous, function, skip=False):
        """运行“整个阶段”，建立该阶段自己的 OpenLineage Run。
        开始先记 START；算法返回后写结果清单，再记 COMPLETE。
        这里的 COMPLETE 指处理完成，样本可能仍是 rejected / needs_review。
        """
        path = self.run / "stages" / (name+".json")
        statefile = self.run / "stages" / (name+".state.json")
        if path.exists():
            # Stages may need item-level repair; completed runs are never re-opened.
            old = read_json(path)
            has_failure = isinstance(old["value"],list) and any(r.get(name,{}).get("execution") in {"failed", "blocked"} for r in old["value"])
            saved_info = read_json(statefile) if statefile.exists() else {}
            same_input = dataset_name(self.config, saved_info.get('input_dataset', 'missing')) == dataset_name(self.config, previous)
            if same_input and saved_info.get('manifest_sha256') == sha256(path) and self.stage_files_valid(old) and not has_failure:
                info = read_json(statefile)
                self.history.append(info)
                return old["value"], info["output_dataset"]
        if skip:
            value = function()
            info = dict(stage=name, execution="blocked", reason="gpu_deferred_by_user", run_id=None,
                        input_dataset=previous, output_dataset=previous)
            info["contract"] = self.task_contract(name, self.id, "blocked", previous, error_code="gpu_deferred_by_user")
            atomic_json(statefile, info)
            self.history.append(info)
            return value, previous
        if statefile.exists():
            info = read_json(statefile)
            # A corrupt completed stage gets a new attempt, not a revived terminal Run.
            if info.get("execution") in {"succeeded", "failed", "blocked"}:
                info = None
        else:
            info = None
        if info is None:
            rid = str(uuid.uuid4())
            info = dict(stage=name, run_id=rid, input_dataset=previous, execution="running")
            atomic_json(statefile, info)
        state = self.state(name, info["run_id"], previous)
        prior = [read_json(p) for part in ("pending", "sent") for p in (self.box.root / part).glob("*.json")]
        if not any(e["run"]["runId"] == info["run_id"] for e in prior):
            self.emit(state, "START")
        try:
            value = function()
        except Exception as error:
            state.update(processing_status="failed", error_code=type(error).__name__)
            self.emit(state,"FAIL")
            info.update(execution="failed", error_code=type(error).__name__)
            info["contract"] = self.task_contract(name, info["run_id"], "failed", previous, error_code=type(error).__name__)
            atomic_json(statefile,info)
            atomic_json(self.run/"state.json",dict(run_id=self.id,execution="interrupted",failed_stage=name,error_code=type(error).__name__))
            self.box.drain(attempts=1)
            raise
        files = []
        for p in (self.run / "checkpoint").glob("*/*.json"):
            files.extend(read_json(p)["files"])
        if name == "semantic_gate":
            files.extend({**f,"path":"artifacts/semantic_gate/"+f["path"]} for f in inventory(self.run/"artifacts/semantic_gate"))
        atomic_json(path, {"value":value, "files":files})
        node = name+"_"+sha256(path)
        state.update(processing_status="succeeded", manifest_uri=path.as_uri(), manifest_sha256=sha256(path))
        self.emit(state, "COMPLETE", node)
        info.update(execution="succeeded", output_dataset=node, manifest_sha256=sha256(path), manifest_uri=path.as_uri())
        info.update(lineage_input_dataset=dataset_name(self.config,previous),lineage_output_dataset=dataset_name(self.config,node),lineage_job=state['job_name'])
        info["contract"] = self.task_contract(name, info["run_id"], "succeeded", previous, (node,))
        atomic_json(statefile, info)
        self.history.append(info)
        return value, node

    def stage_files_valid(self, value):
        try:
            check_files(self.run, value["files"])
            return True
        except (ValueError, OSError):
            return False

    def input_rows(self):
        return [dict(sample_id=s["sample_id"], source=s, asset_id="asset_"+s["sha256"],
                     episode_id="episode_"+digest([s["kind"],s["sha256"]])[:24],
                     human_review_status="pending", training_eligible=False) for s in self.config["inputs"]]

    def input_node(self):
        return self.config.get('upstream',{}).get('dataset_version') or "source_"+digest(self.config["inputs"])

    def prepare(self):
        """冻结运行身份与环境，不运行任何算子。
        相同 Run 的参数和源码摘要必须不变；之后修改配置应初始化新 Run。
        """
        if self.config.get("execution_mode") == "derived_semantic_rescreen":
            raise ValueError("use_rescreen_for_derived_run")
        config_file = self.run / "config.json"
        if config_file.exists():
            identity = read_json(self.run / "identity.json")
            if digest(read_json(config_file)) != self.config_hash \
                    or identity["code_sha256"] != self.code_hash:
                raise ValueError("changed_config_or_code_requires_new_run")
            stored_mode = identity.get("publication_mode", "legacy")
            if stored_mode != self.publication_mode:
                raise ValueError(
                    "changed_publication_mode_requires_new_run")
        else:
            atomic_json(config_file, self.config)
            atomic_json(self.run / "identity.json", dict(
                run_id=self.id, code_sha256=self.code_hash,
                config_sha256=self.config_hash,
                publication_mode=self.publication_mode))
            atomic_json(self.run / "code_manifest.json", self.code_files)
            atomic_bytes(self.run / "code_bundle.zip", self.code_zip)
            atomic_json(self.run / "environment.json", dict(python=platform.python_version(),platform=platform.platform(),
                hostname=platform.node(),gpu_used=False if not self.config["gpu_enabled"] else "not_yet_verified",
                packages={name:importlib.metadata.version(name) for name in ("numpy","scipy","scenedetect","opencv-python-headless","openlineage-python","requests")},
                ffmpeg=subprocess.run(["ffmpeg","-version"],capture_output=True,text=True).stdout.splitlines()[0]))
            generation=validate_generation_origin(self.config)
            if generation:
                origin=self.run/'artifacts/generation_origin';origin.mkdir(parents=True,exist_ok=True)
                atomic_json(origin/'generation_manifest.json',generation)
                producer=Path(self.config['upstream']['manifest_path']).parent
                for name in ('code_bundle.zip','code_manifest.json','history.json'):
                    shutil.copyfile(producer/name,origin/name)
                atomic_json(self.run/'upstream.json',self.config['upstream'])
        self.emit(self.state("workflow",self.id,self.input_node(),parent=False),"START")

    def operations(self, rows):
        """整条业务线的接线表：从这里跳转到每个 REGISTRY.invoke 的实现。
        每步消费 rows 中的上游字段，再把自己的结果加回 rows。
        共享标注请求最多按配置双并发；CPU/GPU 其他步骤默认串行。
        """
        def apply(name, fn):
            def one(row):
                if name != "register" and row["register"]["execution"] != "succeeded":
                    row[name] = dict(execution="blocked", reason="registration_failed")
                else:
                    row[name] = self.item(row, name, {k:v for k,v in row.items() if k != name}, lambda folder: fn(row, folder))
            workers=self.config.get('annotation_workers',1) if name=='qwen' and self.config['qwen'].get('mode')=='shared' else 1
            if workers>1:
                from concurrent.futures import ThreadPoolExecutor
                from contextvars import copy_context
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures=[pool.submit(copy_context().run,one,row) for row in rows]
                    for future in futures:future.result()
            else:
                for row in rows:one(row)
            return rows
        steps = [
                ("register", lambda: apply("register", lambda r,p: REGISTRY.invoke("register",r["source"],p))),
                ("quality", lambda: apply("quality", lambda r,p: REGISTRY.invoke("quality",r["source"],p,self.config["parameters"]))),
                ("duplicates", lambda: REGISTRY.invoke("duplicates",rows,self.config["parameters"].get("phash_distance",8))),
                ("analysis", lambda: apply("analysis", lambda r,p: REGISTRY.invoke("analysis",r["source"],r["quality"],p,self.config["parameters"]))),
                ("source_pose", lambda: apply("source_pose", lambda r,p: REGISTRY.invoke("source_pose",r["source"],r["quality"],p))),
                ("vipe", lambda: apply("vipe", lambda r,p: REGISTRY.invoke("vipe",r["source"],r["analysis"],r["quality"],self.run/r["analysis"]["artifact_dir"],p,self.config))),
                ("qwen", lambda: apply("qwen", lambda r,p: REGISTRY.invoke("qwen",r["source"],r["quality"],r["analysis"],p,self.config,
                    r["source_pose"] if r["source"]["kind"] == "spatialvid" else r["vipe"]))),
                ("semantic_gate", lambda: REGISTRY.invoke("semantic_gate",rows,self.run/"artifacts/semantic_gate")),
                ("segments", lambda: apply("segments", lambda r,p: REGISTRY.invoke("segments",r["source"],r["quality"],p,self.config["parameters"],
                    r["analysis"],r["qwen"],r["source_pose"] if r["source"]["kind"] == "spatialvid" else r["vipe"]))),
        ]
        return dict(steps)

    def run_operation(self, name, rows, node):
        """为一个算子准备必要的运行环境，再交给 stage 执行。
        共享模型不启动本地 Qwen；本地轨迹进程只在对应阶段按配置使用。
        """
        fn = self.operations(rows)[name]
        def wrapped():
            context = qwen_service(self.config["qwen"], self.run/"runtime/qwen") if name == "qwen" and self.config["gpu_enabled"] and self.config["qwen"].get("mode") != "shared" else contextlib.nullcontext()
            if name=='vipe' and any(r['source']['kind']!='spatialvid' for r in rows) and self.config['gpu_enabled'] and self.config.get('trajectory',{}).get('backend','vipe')!='vipe':
                context=pi3_service(self.config['pi3'],self.run/'runtime/pi3')
            with context:
                return fn()
        skip = not self.config["gpu_enabled"] and ((name == "vipe" and any(r['source']['kind']!='spatialvid' for r in rows)) or (name == "qwen" and self.config["qwen"].get("mode") != "shared"))
        return self.stage(name,node,wrapped,skip=skip)

    def write_environment(self, rows):
        environment = read_json(self.run / "environment.json")
        environment["gpu_used"] = any(s.get("model_called") for r in rows for s in r.get("vipe", {}).get("shots", [])) or (self.config["qwen"].get("mode") != "shared" and any(r.get("qwen", {}).get("model_called") for r in rows))
        environment["shared_model_called"] = self.config["qwen"].get("mode") == "shared" and any(r.get("qwen", {}).get("model_called") for r in rows)
        if self.config["gpu_enabled"]:
            environment["runtime_packages"] = {}
            for name in ("qwen", "vipe"):
                python = self.config[name].get("python")
                if python:
                    code = "import importlib.metadata as m,json; print(json.dumps({p:m.version(p) for p in ['torch','transformers','numpy'] if m.packages_distributions().get(p)}))"
                    result = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=90)
                    environment["runtime_packages"][name] = json.loads(result.stdout) if result.returncode == 0 else {"capture_failed": True}
        atomic_json(self.run / "environment.json", environment)
        return environment

    def freeze(self, rows, duplicate_report, node):
        """只整理已算好的产物，再调用发布与验收。
        不会为了发布重新提取轨迹或生成 Caption；原模型响应原样保留。
        """
        atomic_json(self.run / "results.json", rows)
        atomic_json(self.run / "duplicates.json", duplicate_report)
        self.write_environment(rows)
        with span('publish.freeze_files', kind='stage', name_key='publish'):
            publication = REGISTRY.invoke("publish", self.root, self.id, rows, self.config, self.history, self.code_hash)
        return self.finalize(publication, node)

    def freeze_sequence(self, rows, duplicate_report):
        """Freeze sequence-run receipts without creating a legacy publication."""
        atomic_json(self.run / "results.json", rows)
        atomic_json(self.run / "duplicates.json", duplicate_report)
        self.write_environment(rows)
        verification = sequence_run_verification(self.run, rows, self.config)
        atomic_json(self.run / "reports/sequence_verification.json",
                    verification)
        atomic_json(self.run / "stage_history.json", self.history)
        state = dict(verification, run_id=self.id, execution="processed",
                     sequence_verification=verification)
        atomic_json(self.run / "state.json", state)
        return state

    @recorded_run
    def execute(self, stop_after=None):
        if stop_after is not None and stop_after not in VIDEO_ORDER[:-1]:
            raise ValueError('unknown_stop_after_stage')
        with locked(self.run / "run.lock"):
            self.prepare()
            if getattr(self, "publish_legacy", True) \
                    and (self.run / "publication.json").exists():
                self.history=read_json(self.run/"stage_history.json")
                pub=read_json(self.run/"publication.json")
                last=self.history[-1]
                return self.finalize(pub,last["input_dataset"] if last["stage"]=="publish" else last["output_dataset"])
            rows,node,duplicate_report=self.input_rows(),self.input_node(),None
            for name in VIDEO_ORDER[:-1]:
                value, node = self.run_operation(name,rows,node)
                if name == "duplicates":
                    duplicate_report = value
                else:
                    rows = value
                atomic_json(self.run / "stage_history.json", self.history)
                if stop_after == name:
                    atomic_json(self.run / "state.json", dict(run_id=self.id, execution="interrupted_for_test", last_stage=name))
                    return {"run_id":self.id, "execution":"interrupted_for_test"}
            if getattr(self, "publish_legacy", True):
                return self.freeze(rows,duplicate_report,node)
            return self.freeze_sequence(rows, duplicate_report)

    def finalize(self,publication,node):
        state = self.state("publish", publication["publication_run_id"], node)
        self.emit(state,"START")
        state.update(processing_status="succeeded",manifest_uri=publication["manifest_uri"],manifest_sha256=publication["manifest_sha256"])
        self.emit(state,"COMPLETE",publication["dataset_version"])
        if not any(s["stage"]=="publish" for s in self.history):
            self.history.append(dict(stage="publish",execution="succeeded",run_id=state["run_id"],
                input_dataset=node,output_dataset=publication["dataset_version"],manifest_sha256=state["manifest_sha256"],
                lineage_input_dataset=dataset_name(self.config,node),lineage_output_dataset=dataset_name(self.config,publication['dataset_version']),lineage_job=state['job_name'],
                contract=self.task_contract("publish",state["run_id"],"succeeded",node,(publication["dataset_version"],))))
        atomic_json(self.run / "stage_history.json", self.history)
        root_state=self.state("workflow",self.id,self.config.get("upstream",{}).get("dataset_version") or "source_"+digest(self.config["inputs"]),parent=False)
        root_state.update(processing_status="succeeded",manifest_uri=state["manifest_uri"],manifest_sha256=state["manifest_sha256"])
        self.emit(root_state,"COMPLETE",publication["dataset_version"])
        with span('lineage.deliver_outbox', kind='stage', name_key='lineage_delivery'):
            self.box.drain(attempts=1)
        atomic_json(self.root / "latest.json", {"run_id":self.id})
        with span('verification.independent_files_and_lineage', kind='stage', name_key='verification'):
            result = verify(self.root,self.id,live=True)
        atomic_json(self.run / "reports/verification.json",result)
        atomic_json(self.run / "state.json",result)
        return result

    def finalize_sequence(self, export_result):
        """Bind one verified sequence package to this run and finish its lineage."""
        dataset_dir = Path(export_result["dataset_dir"])
        dataset_id = export_result["dataset_id"]
        manifest_path = dataset_dir / "manifest.json"
        manifest_sha256 = export_result.get("manifest_sha256")
        with locked(self.run / "run.lock"):
            receipt_root = self.run / "sequence_exports"
            receipt_root.mkdir(parents=True, exist_ok=True)
            for path in receipt_root.glob("*.json"):
                other = read_json(path)
                if other.get("dataset_id") != dataset_id:
                    raise ValueError("sequence_export_identity_conflict")
            if not manifest_path.is_file() \
                    or sha256(manifest_path) != manifest_sha256:
                raise ValueError("sequence_export_manifest_changed")
            manifest = read_json(manifest_path)
            if manifest.get("dataset_id") != dataset_id:
                raise ValueError("sequence_export_manifest_changed")
            verification = verify_sequence_dataset(dataset_dir)
            if not verification["passed"]:
                raise ValueError(
                    "sequence_export_verification_failed: "
                    + "; ".join(verification["errors"][:3]))
            receipt_path = receipt_root / (dataset_id + ".json")
            if receipt_path.exists():
                receipt = read_json(receipt_path)
            else:
                history = self.history
                history_path = self.run / "stage_history.json"
                if not history and history_path.is_file():
                    history = read_json(history_path)
                input_dataset = (history[-1].get("output_dataset")
                                 if history else self.input_node())
                receipt = {
                    "run_id": self.id,
                    "export_run_id": str(uuid.uuid4()),
                    "dataset_id": dataset_id,
                    "dataset_dir": str(dataset_dir),
                    "manifest_uri": export_result.get("manifest_uri")
                    or manifest_path.as_uri(),
                    "manifest_sha256": manifest_sha256,
                    "input_dataset": input_dataset,
                    "execution": "pending_finalize",
                }
                atomic_json(receipt_path, receipt)
            if receipt.get("execution") == "succeeded":
                state_path = self.run / "state.json"
                if state_path.is_file():
                    final_state = read_json(state_path)
                    if final_state.get("execution") == "succeeded" \
                            and final_state.get("dataset_id") == dataset_id \
                            and final_state.get("manifest_sha256") \
                            == manifest_sha256:
                        return final_state
            receipt["execution"] = "pending_finalize"
            atomic_json(receipt_path, receipt)
            state = self.state("sequence_export", receipt["export_run_id"],
                               receipt["input_dataset"])
            self.emit(state, "START")
            state.update(processing_status="succeeded",
                         manifest_uri=receipt["manifest_uri"],
                         manifest_sha256=receipt["manifest_sha256"])
            self.emit(state, "COMPLETE", dataset_id)
            if not any(entry.get("stage") == "sequence_export"
                       for entry in self.history):
                self.history.append(dict(
                    stage="sequence_export", execution="succeeded",
                    run_id=receipt["export_run_id"],
                    input_dataset=receipt["input_dataset"],
                    output_dataset=dataset_id,
                    manifest_sha256=receipt["manifest_sha256"],
                    lineage_input_dataset=dataset_name(
                        self.config, receipt["input_dataset"]),
                    lineage_output_dataset=dataset_name(
                        self.config, dataset_id),
                    lineage_job=state["job_name"],
                    contract=self.task_contract(
                        "sequence_export", receipt["export_run_id"],
                        "succeeded", receipt["input_dataset"],
                        (dataset_id,))))
            atomic_json(self.run / "stage_history.json", self.history)
            root_input = (self.config.get("upstream", {}).get(
                "dataset_version") or self.input_node())
            root_state = self.state("workflow", self.id, root_input,
                                    parent=False)
            root_state.update(
                processing_status="succeeded",
                manifest_uri=receipt["manifest_uri"],
                manifest_sha256=receipt["manifest_sha256"])
            self.emit(root_state, "COMPLETE", dataset_id)
            with span('lineage.deliver_outbox', kind='stage',
                      name_key='lineage_delivery'):
                self.box.drain(attempts=1)
            atomic_json(self.root / "latest.json", {"run_id": self.id})
            sequence_verification = {}
            verification_path = self.run / "reports/sequence_verification.json"
            if verification_path.is_file():
                sequence_verification = read_json(verification_path)
            final_state = {
                "run_id": self.id,
                "execution": "succeeded",
                "dataset_id": dataset_id,
                "manifest_uri": receipt["manifest_uri"],
                "manifest_sha256": receipt["manifest_sha256"],
                "processing_complete": bool(
                    export_result.get("processing_complete")),
                "sequence_available": bool(
                    export_result.get("sequence_available")),
                "sequence_verification": sequence_verification,
                "pending_events": self.box.pending,
            }
            atomic_json(self.run / "state.json", final_state)
            receipt["execution"] = "succeeded"
            atomic_json(receipt_path, receipt)
            return final_state


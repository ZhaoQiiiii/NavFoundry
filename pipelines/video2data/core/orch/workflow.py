"""视频主工作流：把四阶段主链接成一条可恢复、可追溯的处理线。

建议先读 operations() 看数据流，再读 item()/stage() 看缓存和血缘，
最后读 freeze_sequence()/finalize_sequence() 看验收与终结。算法实现均通过 REGISTRY 调用。
rows 中一条记录代表一个输入样本，各阶段把结果追加在 register/quality/analysis/vipe 字段。
阶段执行成功只表示程序执行完，不代表样本质量合格、人工审核通过或可训练。
"""
import io
import json
import re
import uuid
import zipfile
import platform
import importlib.metadata
import subprocess
from pathlib import Path

from video2data.core.shared.lineage.client import Outbox, make_event
from video2data.core.shared.lineage.naming import dataset_name, job_name
from video2data.core.shared.storage.local import atomic_bytes, atomic_json, check_files, digest, inventory, locked, read_json, sha256
from video2data.core.profiles.run_config import reject_removed_config_fields
from video2data.core.shared.utils.logger import get_logger, start_run_logging
from video2data.core.shared.utils.timing import recorded_run, timed, span
from video2data.core.shared.contracts import TaskContext, TaskResult, reject_embedded_secrets
from video2data.core.stages.registry import REGISTRY, STAGES, VIDEO_ORDER
from video2data.core.verify.video import sequence_run_verification
from video2data.core.verify.sequence_bundle import verify_sequence_dataset

__all__ = ['Workflow', 'STAGES', 'snapshot', 'validate_config']


def snapshot():
    """保存本次真正使用的代码文件与摘要。
    注释也属于源码，因此改过代码后要新建 Run，不能让旧运行悄悄换实现。
    """
    base = Path(__file__).resolve().parents[3]
    paths = [p for directory in ("video2data",)
             for p in (base/directory).rglob("*") if p.is_file() and p.suffix in {".py", ".html", ".json", ".yaml"}
             and ".venvs" not in p.parts and "__pycache__" not in p.parts
             and not p.name.startswith("test_") and not p.name.endswith(".local.json")]
    records, buff = [], io.BytesIO()
    with zipfile.ZipFile(buff, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            record = dict(path=path.relative_to(base).as_posix(), sha256=sha256(path))
            archive.writestr(zipfile.ZipInfo(record["path"], (2020, 1, 1, 0, 0, 0)), path.read_bytes())
            records.append(record)
    return records, buff.getvalue()


def validate_config(config):
    reject_embedded_secrets(config)
    reject_removed_config_fields(config)
    for removed in ("trajectory", "pi3"):
        if removed in config:
            raise ValueError(removed + "_config_removed")
    root = Path(config["root"])
    if not root.is_absolute() or root.resolve() in {Path("/"), Path.home()}:
        raise ValueError("unsafe_processing_root")
    limit = config.get('batch_limit', 16)
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError('invalid_batch_limit')
    if config.get('lineage_naming') not in {None, 'zh_v1', 'zh_v2'}:
        raise ValueError('unknown_lineage_naming')
    if type(config["gpu_enabled"]) is not bool or not 1 <= len(config["inputs"]) <= limit:
        raise ValueError("invalid_scope")
    seen = set()
    for row in config["inputs"]:
        if row.get("kind") == "spatialvid":
            raise ValueError("spatialvid_input_removed")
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
    return config


class Workflow:
    def __init__(self, config, run_id=None):
        self.name = "video_to_review"
        self.config = validate_config(config)
        self.logger = get_logger(f"workflow.{self.name}")
        self.root = Path(config["root"])
        self.id = str(uuid.UUID(run_id)) if run_id else str(uuid.uuid4())
        self.run = self.root / "runs" / self.id
        self.code_files, self.code_zip = snapshot()
        self.code_hash = digest(self.code_files)
        self.config_hash = digest(config)
        self.box = Outbox(self.run / "outbox", config["lineage_endpoint"])
        self.history = []

    def start_logging(self):
        """Enable the per-run log file only when execution actually begins."""
        return start_run_logging(self.run / "logs")

    @property
    def stage_order(self):
        """Stage order for this workflow; readable on bare test fixtures."""
        return VIDEO_ORDER

    def run_tasks(self, stop_after=None):
        return self.execute(stop_after)

    def task_contract(self, name, run_id, execution, inputs, outputs=(), error_code=None):
        op = REGISTRY.get(name)
        return TaskResult(name, op.category, TaskContext(run_id, self.config["namespace"], self.code_hash, self.config_hash),
            execution, (inputs,), tuple(outputs), error_code=error_code).to_dict()

    def state(self, stage, run_id, input_dataset, parent=True):
        return dict(run_id=run_id, batch_id="video-curation", namespace=self.config["namespace"],
            job_name=job_name(self.config, stage), stage=stage, input_dataset=dataset_name(self.config, input_dataset),
            code_sha256=self.code_hash, parameters=self.config["parameters"] | {"models": {"vipe": self.config.get("vipe")}},
            processing_status="running", training_eligible=False,
            parent_run_id=self.id if parent else None,
            **({"parent_job": {"namespace": self.config["namespace"], "name": job_name(self.config, 'workflow')}} if parent else {}))

    @timed('lineage.event_to_outbox')
    def emit(self, state, kind, output=None):
        for part in ("pending", "sent"):
            for path in (self.box.root / part).glob("*.json"):
                old = read_json(path)
                if old["run"]["runId"] == state["run_id"] and old["eventType"] == kind:
                    return  # Reuse the durable event, including its original timestamp.
        self.box.enqueue(make_event(state, kind, dataset_name(self.config, output) if output else None))

    @timed('sample.execute', kind='sample', argument='row')
    def item(self, row, name, dependency, function):
        """运行“一个样本的一个算子”，并管理它的 checkpoint。
        缓存键包含来源、上游结果、参数和代码摘要；复用前重算产物哈希。
        失败结果保留原因，不能仅因文件存在就跳过，也不会覆盖已发布文件。
        """
        key = digest([row["source"], name, dependency, self.config_hash, self.code_hash])
        cache = self.run / "checkpoint" / row["sample_id"] / (name + ".json")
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
            files = [{**r, "path": relative + "/" + r["path"]} for r in inventory(folder)]
            atomic_json(cache, dict(key=key, result=result, files=files))
        return result

    @timed('stage.execute', kind='stage', argument='name')
    def stage(self, name, previous, function, skip=False):
        """运行“整个阶段”，建立该阶段自己的 OpenLineage Run。
        开始先记 START；算法返回后写结果清单，再记 COMPLETE。
        这里的 COMPLETE 指处理完成，样本可能仍是 rejected / needs_review。
        """
        path = self.run / "stages" / (name + ".json")
        statefile = self.run / "stages" / (name + ".state.json")
        if path.exists():
            # Stages may need item-level repair; completed runs are never re-opened.
            old = read_json(path)
            has_failure = isinstance(old["value"], list) and any(r.get(name, {}).get("execution") in {"failed", "blocked"} for r in old["value"])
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
            self.emit(state, "FAIL")
            info.update(execution="failed", error_code=type(error).__name__)
            info["contract"] = self.task_contract(name, info["run_id"], "failed", previous, error_code=type(error).__name__)
            atomic_json(statefile, info)
            atomic_json(self.run / "state.json", dict(run_id=self.id, execution="interrupted", failed_stage=name, error_code=type(error).__name__))
            self.box.drain(attempts=1)
            raise
        files = []
        for p in (self.run / "checkpoint").glob("*/*.json"):
            files.extend(read_json(p)["files"])
        atomic_json(path, {"value": value, "files": files})
        node = name + "_" + sha256(path)
        state.update(processing_status="succeeded", manifest_uri=path.as_uri(), manifest_sha256=sha256(path))
        self.emit(state, "COMPLETE", node)
        info.update(execution="succeeded", output_dataset=node, manifest_sha256=sha256(path), manifest_uri=path.as_uri())
        info.update(lineage_input_dataset=dataset_name(self.config, previous), lineage_output_dataset=dataset_name(self.config, node), lineage_job=state['job_name'])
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
        return [dict(sample_id=s["sample_id"], source=s, asset_id="asset_" + s["sha256"],
                     episode_id="episode_" + digest([s["kind"], s["sha256"]])[:24],
                     human_review_status="pending", training_eligible=False) for s in self.config["inputs"]]

    def input_node(self):
        return self.config.get('upstream', {}).get('dataset_version') or "source_" + digest(self.config["inputs"])

    def prepare(self):
        """冻结运行身份与环境，不运行任何算子。
        相同 Run 的参数和源码摘要必须不变；之后修改配置应初始化新 Run。
        """
        config_file = self.run / "config.json"
        if config_file.exists():
            identity = read_json(self.run / "identity.json")
            if digest(read_json(config_file)) != self.config_hash \
                    or identity["code_sha256"] != self.code_hash:
                raise ValueError("changed_config_or_code_requires_new_run")
            stored_mode = identity.get("publication_mode", "legacy")
            if stored_mode != "sequence":
                raise ValueError("changed_publication_mode_requires_new_run")
        else:
            atomic_json(config_file, self.config)
            atomic_json(self.run / "identity.json", dict(
                run_id=self.id, code_sha256=self.code_hash,
                config_sha256=self.config_hash,
                publication_mode="sequence"))
            atomic_json(self.run / "code_manifest.json", self.code_files)
            atomic_bytes(self.run / "code_bundle.zip", self.code_zip)
            atomic_json(self.run / "environment.json", dict(python=platform.python_version(), platform=platform.platform(),
                hostname=platform.node(), gpu_used=False if not self.config["gpu_enabled"] else "not_yet_verified",
                packages={name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scenedetect", "opencv-python-headless", "openlineage-python", "requests")},
                ffmpeg=subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]))
        self.emit(self.state("workflow", self.id, self.input_node(), parent=False), "START")

    def operations(self, rows):
        """四阶段主链接线表：从这里跳转到每个 REGISTRY.invoke 的实现。
        每步消费 rows 中的上游字段，再把自己的结果加回 rows。
        """
        def apply(name, fn):
            def one(row):
                if name != "register" and row["register"]["execution"] != "succeeded":
                    row[name] = dict(execution="blocked", reason="registration_failed")
                else:
                    row[name] = self.item(row, name, {k: v for k, v in row.items() if k != name}, lambda folder: fn(row, folder))
            for row in rows:
                one(row)
            return rows
        steps = [
            ("register", lambda: apply("register", lambda r, p: REGISTRY.invoke("register", r["source"], p))),
            ("quality", lambda: apply("quality", lambda r, p: REGISTRY.invoke("quality", r["source"], p, self.config["parameters"]))),
            ("analysis", lambda: apply("analysis", lambda r, p: REGISTRY.invoke("analysis", r["source"], r["quality"], p, self.config["parameters"]))),
            ("vipe", lambda: apply("vipe", lambda r, p: REGISTRY.invoke("vipe", r["source"], r["analysis"], r["quality"], self.run / r["analysis"]["artifact_dir"], p, self.config))),
        ]
        return dict(steps)

    def run_operation(self, name, rows, node):
        """为一个算子准备必要的运行环境，再交给 stage 执行。
        CPU 环境不调用 ViPE。
        """
        fn = self.operations(rows)[name]
        skip = not self.config["gpu_enabled"] and name == "vipe"
        return self.stage(name, node, fn, skip=skip)

    def write_environment(self, rows):
        environment = read_json(self.run / "environment.json")
        environment["gpu_used"] = any(
            s.get("model_called") for r in rows
            for s in r.get("vipe", {}).get("shots", []))
        if self.config["gpu_enabled"]:
            environment["runtime_packages"] = {}
            python = (self.config.get("vipe") or {}).get("python")
            if python:
                code = "import importlib.metadata as m,json; print(json.dumps({p:m.version(p) for p in ['torch','transformers','numpy'] if m.packages_distributions().get(p)}))"
                result = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=90)
                environment["runtime_packages"]["vipe"] = json.loads(result.stdout) if result.returncode == 0 else {"capture_failed": True}
        atomic_json(self.run / "environment.json", environment)
        return environment

    def freeze_sequence(self, rows, duplicate_report=None):
        """Freeze sequence-run receipts without creating legacy export files."""
        atomic_json(self.run / "results.json", rows)
        atomic_json(self.run / "duplicates.json", duplicate_report or {
            "groups": [], "execution": "not_executed",
            "reason": "duplicates_removed"})
        self.write_environment(rows)
        verification = sequence_run_verification(self.run, rows, self.config)
        atomic_json(self.run / "reports/sequence_verification.json", verification)
        atomic_json(self.run / "stage_history.json", self.history)
        state = dict(verification, run_id=self.id, execution="processed",
                     sequence_verification=verification)
        atomic_json(self.run / "state.json", state)
        return state

    @recorded_run
    def execute(self, stop_after=None):
        stages = self.stage_order
        if stop_after is not None and stop_after not in stages:
            raise ValueError('unknown_stop_after_stage')
        with locked(self.run / "run.lock"):
            self.start_logging()
            self.prepare()
            rows, node = self.input_rows(), self.input_node()
            for name in stages:
                value, node = self.run_operation(name, rows, node)
                rows = value
                atomic_json(self.run / "stage_history.json", self.history)
                if stop_after == name:
                    atomic_json(self.run / "state.json", dict(run_id=self.id, execution="interrupted_for_test", last_stage=name))
                    return {"run_id": self.id, "execution": "interrupted_for_test"}
            return self.freeze_sequence(rows, None)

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

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid
import zipfile
from importlib.metadata import version

import numpy as np
from video2data.common.base.base_workflow import BaseWorkflow
from video2data.common.lineage.client import Outbox, make_event, clean_error, utc_now
from video2data.common.storage.local import atomic_json, atomic_bytes, canonical, digest, sha256, read_json, inventory, fsync_dir, locked
from video2data.tasks.base import DroneTask, DataError
from video2data.tasks.acquisition import acquire, file_record
from video2data.tasks.processing import prepare, save_npz
from video2data.tasks.conversion import render_chunk
from video2data.tasks.evaluation import verify_files, verify_run

JOB = "mine_rosbag_to_review"


def code_bundle():
    base = Path(__file__).resolve().parents[3]
    files = sorted(p for folder in ("video2data",)
                   for p in (base/folder).rglob("*") if p.is_file() and p.suffix in {".py", ".json"}
                   and not p.name.startswith("test_") and "__pycache__" not in p.parts)
    rows = [{"path": p.relative_to(base).as_posix(), "sha256": sha256(p)} for p in files]
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, row in zip(files, rows):
            entry = zipfile.ZipInfo(row["path"], (2020,1,1,0,0,0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, path.read_bytes())
    return digest(rows), rows, data.getvalue()


def environment_report():
    import platform
    return {"python": platform.python_version(), "system": platform.system(),
            "dependencies": {name:version(name) for name in
               ("ray","openlineage-python","rosbags","numpy","Pillow","jsonschema","PyYAML")},
            "requested_gpus": 0}


class MineReviewWorkflow(BaseWorkflow):
    def __init__(self, config, run_id=None, parent_run_id=None, batch_id=None):
        self.profile = config
        self.run_id = str(uuid.UUID(run_id)) if run_id else str(uuid.uuid4())
        self.run_dir = config.root / "runs" / self.run_id
        self.resuming = run_id is not None
        self.parent_run_id = parent_run_id
        self.batch_id = batch_id or ("mine-review-" + self.run_id[:8])
        if not self.batch_id.replace("-", "").replace("_", "").isalnum():
            raise DataError("invalid_batch_id")
        super().__init__(JOB, config={"data": {"output_path": str(self.run_dir)}})

    def prepare_output(self):
        # BaseWorkflow's temp lifecycle remains unchanged for existing workflows. Durable
        # drone state is deliberately outside temp and is never cleaned here.
        self.run_dir.mkdir(parents=True, exist_ok=self.resuming)
        for name in ("output", "checkpoint", "events", "reports"):
            (self.run_dir/name).mkdir(exist_ok=True)

    def cleanup_temp(self):
        pass  # This workflow creates no disposable temp directory.

    def save(self):
        atomic_json(self.run_dir/"state.json", self.state)

    def emit(self, name, event_type, output=None):
        path = self.run_dir/"events"/(name+".json")
        if not path.exists():
            atomic_json(path, make_event(self.state, event_type, output))
        self.outbox.enqueue(read_json(path))

    def run_tasks(self, stop_after_chunks=None):
        with locked(self.run_dir/"run.lock"):
            return self.execute(stop_after_chunks)

    def execute(self, stop_after_chunks):
        c = self.profile
        c.check_environment()
        code_hash, code_files, code_zip = code_bundle()
        source = file_record(c.source)
        if self.resuming:
            self.state = read_json(self.run_dir/"state.json")
            if self.state["processing_status"] in {"failed", "cancelled"}:
                raise DataError("terminal_run_requires_new_run_with_parent")
            if (self.state["source_sha256"] != source["sha256"] or self.state["code_sha256"] != code_hash
                or self.state["parameters"] != c.parameters() or self.state["namespace"] != c.namespace):
                raise DataError("resume_identity_mismatch_create_new_run")
        else:
            if self.parent_run_id:
                uuid.UUID(self.parent_run_id)
                if not (c.root/"runs"/self.parent_run_id/"state.json").is_file():
                    raise DataError("parent_run_missing")
            self.state = {"run_id": self.run_id, "batch_id": self.batch_id, "created_at": utc_now(),
                "namespace": c.namespace, "job_name": JOB, "source_sha256": source["sha256"],
                "source_uri": source["source_uri"], "code_sha256": code_hash,
                "parameters": c.parameters(), "schema_base_url": c.schema_base_url,
                "input_dataset": "source_"+source["sha256"], "output_dataset": "review_"+self.run_id,
                "parent_run_id": self.parent_run_id, "stage": "acquisition", "processing_status": "running",
                "publication_status": "pending", "lineage_status": "pending", "training_eligible": False,
                "stage_history": [], "attempts": 0}
            atomic_json(self.run_dir/"config.json", c.snapshot())
            atomic_json(self.run_dir/"code_manifest.json", code_files)
            atomic_bytes(self.run_dir/"code_bundle.zip", code_zip)
            atomic_json(self.run_dir/"environment.json", environment_report())
            self.save()
        self.outbox = Outbox(self.run_dir/"outbox", c.endpoint)
        self.emit("000-start", "START")
        self.outbox.drain(attempts=1)
        if self.state["processing_status"] == "succeeded":
            return self.finish_delivery()
        self.state["attempts"] += 1
        self.state["processing_status"] = "running"
        self.save()
        started = time.monotonic()
        try:
            task = DroneTask("rosbag_episode_adapter", lambda _: acquire(c), self.run_dir)
            item = task.run({"source_uri": source["source_uri"]})
            if item["source_sha256"] != self.state["source_sha256"]:
                raise DataError("source_changed_since_registration")
            atomic_json(self.run_dir/"item.json", item)
            key = digest({"source": source["sha256"], "code": code_hash, "parameters": c.parameters()})
            self.stage("processing")
            prepared, reused = prepare(c, item, self.run_dir, key)
            self.state["prepare_reused"] = reused
            self.stage("conversion")
            results = self.render(prepared, key, stop_after_chunks)
            if results is None:
                return self.state
            self.stage("evaluation")
            target = c.root/"published"/self.run_id
            if target.exists():
                # Crash after publication but before state/event commit.
                verify_files(target, c)
                manifest = read_json(target/"dataset_manifest.json")
                if manifest["run_id"] != self.run_id or manifest["code_sha256"] != code_hash:
                    raise DataError("publication_identity_mismatch")
            else:
                stage = self.run_dir/"publication"
                stage.mkdir(exist_ok=True)
                self.finalize(item, prepared, results, stage, started)
                verify_files(stage, c)
                target.parent.mkdir(parents=True, exist_ok=True)
                stage.rename(target)
                fsync_dir(target.parent)
            self.state.update(stage="published", processing_status="succeeded", publication_status="published",
                manifest_uri=(target/"dataset_manifest.json").as_uri(),
                manifest_sha256=sha256(target/"dataset_manifest.json"), completed_at=utc_now())
            self.save()
            return self.finish_delivery()
        except KeyboardInterrupt:
            self.fail("cancelled", {"type": "KeyboardInterrupt", "code": "user_cancelled"}, "ABORT")
            raise
        except Exception as exc:
            self.fail("failed", clean_error(exc), "FAIL")
            raise

    def stage(self, name):
        self.state["stage"] = name
        self.state["stage_history"].append({"stage": name, "at": utc_now(), "attempt": self.state["attempts"]})
        self.save()
        self.emit(f"running-{self.state['attempts']:03d}-{name}", "RUNNING")

    def fail(self, status, error, event_type):
        self.state.update(processing_status=status, error=error)
        self.save()
        atomic_json(self.run_dir/"output"/"rejected.json", {"sample_id": self.state["input_dataset"],
                    "source_uri": self.state["source_uri"], "is_valid": False, "invalid_reason": [error],
                    "training_eligible": False, "run_id": self.run_id})
        self.emit("999-terminal", event_type)
        self.outbox.drain(attempts=1)

    def render(self, prepared, key, stop_after_chunks):
        c = self.profile
        root = self.run_dir/"checkpoint"
        specs = []
        prep_hash = sha256(root/"prepare"/"checkpoint.json")
        for start in range(0,len(prepared["rows"]),c.chunk_size):
            number = start//c.chunk_size
            specs.append({"chunk": number, "root": str(root/f"chunk_{number:04d}"),
                "prepare_root": str(root/"prepare"), "prepare_hash": prep_hash, "run_key": key,
                "rows": prepared["rows"][start:start+c.chunk_size], "center_xy": prepared["center_xy"],
                "span": c.span, "grid": c.grid})
        results = []
        if c.executor == "serial":
            for spec in specs:
                results.append(render_chunk(spec))
                if stop_after_chunks and len(results)>=stop_after_chunks:
                    return self.interrupted(results)
        else:
            import ray
            ray.init(num_cpus=c.concurrency, num_gpus=0, include_dashboard=False,
                     object_store_memory=128*1024**2, _node_ip_address="127.0.0.1",
                     log_to_driver=False, ignore_reinit_error=False)
            try:
                remote = ray.remote(num_cpus=1, num_gpus=0, max_retries=0)(render_chunk)
                # Bounded waves, each task is one process without nested pools.
                width = 1 if stop_after_chunks else c.concurrency
                for start in range(0,len(specs),width):
                    refs = [remote.remote(s) for s in specs[start:start+width]]
                    results.extend(ray.get(refs))
                    atomic_json(self.run_dir/"reports"/"chunks.json", results)
                    if stop_after_chunks and len(results)>=stop_after_chunks:
                        return self.interrupted(results)
            finally:
                ray.shutdown()
        results.sort(key=lambda r:r["chunk"])
        self.state["chunks"] = results
        self.save()
        atomic_json(self.run_dir/"reports"/"chunks.json", results)
        return results

    def interrupted(self, results):
        # Explicit nonterminal fault-injection checkpoint, not a fake success.
        self.state.update(processing_status="interrupted", chunks=results)
        self.save()
        return None

    def finalize(self, item, prepared, chunks, stage, started):
        c = self.profile
        frames = stage/"frames"
        frames.mkdir(exist_ok=True)
        arrays = {k:[] for k in ("count","min_height","max_height","valid_mask")}
        mapping, resources = [], []
        for chunk in chunks:
            p = Path(chunk["path"])
            with np.load(p/"chunk.npz", allow_pickle=False) as data:
                for name in arrays:
                    arrays[name].append(data[name])
            mapping.extend(read_json(p/"mapping.json"))
            resources.append(read_json(p/"resource.json") | {"chunk":chunk["chunk"],"reused":chunk["reused"]})
            for image in p.glob("frame_*.png"):
                atomic_bytes(frames/image.name, image.read_bytes())
        save_npz(stage/"bev.npz", **{k:np.concatenate(v) for k,v in arrays.items()},
                 record_ns=np.array([m["record_ns"] for m in mapping],np.int64),
                 header_ns=np.array([m["header_ns"] for m in mapping],np.int64))
        atomic_bytes(stage/"frame_mapping.jsonl", b"".join(canonical(m)+b"\n" for m in mapping))
        partial = stage/"preview.partial.mp4"
        process = subprocess.run([c.ffmpeg,"-v","error","-y","-framerate","10","-i",str(frames/"frame_%04d.png"),
            "-frames:v",str(len(mapping)),"-c:v","libx264","-threads","2","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(partial)],capture_output=True)
        if process.returncode:
            raise DataError("preview_encode_failed")
        with partial.open("rb") as f:
            os.fsync(f.fileno())
        partial.replace(stage/"preview.mp4")
        geometry = {"run_id":self.run_id,"operator":"bev_statistical_projection","operator_version":"1.0.0",
            "episode_id":item["episode_id"],"source_asset_id":item["bag_asset"]["asset_id"],
            "source_topic":prepared["topic"],"frame_id":prepared["frame_id"],"center_xy":prepared["center_xy"],
            "span_native_units":c.span,"grid":c.grid,"stride":c.stride,"parameters":c.parameters(),
            "frame_count":len(mapping),"code_sha256":self.state["code_sha256"],
            "coordinate_status":"unverified","unit_status":"unverified","causal_status":"unverified",
            "axis_convention":"array[y,x]; preview flips y; source frame unchanged",
            "preview_fps":10,"preview_time_is_capture_time":False,"point_age":"unknown",
            "training_eligible":False,"warnings":["坐标和单位未确认，仅供检查","未做去畸变、机体坐标变换或跨模态同步",
                "点云是否含历史累计尚未确认，不能用于因果训练","无点区域是未知，不代表空闲；高度不是离地高度"]}
        atomic_json(stage/"geometry.json",geometry)
        atomic_json(stage/"asset_manifest.json",item["asset_manifest"])
        atomic_json(stage/"episode_manifest.json",item["episode_manifest"])
        atomic_json(stage/"quality_report.json",{"quality_status":"needs_review","is_valid":True,
            "invalid_reason":[],"training_eligible":False,"usage_eligibility":item["usage_eligibility"],
            "bag":item["acquisition_info"],"pointcloud_scope":prepared["quality_scope"],
            "empty_frames":prepared["empty_frames"],"not_executed":["alignment","segmentation","annotation"]})
        atomic_json(stage/"resource_report.json",{"executor":c.executor,"concurrency":c.concurrency,
            "requested_gpus":0,"chunks":resources,"elapsed_seconds":time.monotonic()-started})
        atomic_json(stage/"run_report.json",{"run_id":self.run_id,"batch_id":self.state["batch_id"],
            "code_sha256":self.state["code_sha256"],"source_sha256":self.state["source_sha256"],
            "parameters":c.parameters(),"parent_run_id":self.state["parent_run_id"],
            "stage_history":self.state["stage_history"],"lineage_delivery":"see_run_outbox_and_independent_verification",
            "environment":environment_report(),"training_eligible":False})
        for name in ("code_bundle.zip","code_manifest.json"):
            atomic_bytes(stage/name,(self.run_dir/name).read_bytes())
        # Preserve source metadata and previous stage results in the JSONL
        # contract. Derived stages append fields instead of dropping evidence.
        output_item = dict(item)
        output_item.update(conversion_info={"artifact_id":"artifact_"+self.run_id,"frame_count":len(mapping)},
                           evaluation_info={"quality_status":"needs_review"},training_eligible=False)
        atomic_bytes(stage/"items.jsonl",canonical(output_item)+b"\n")
        files = [r for r in inventory(stage) if r["path"] != "dataset_manifest.json"]
        manifest = {"schema_version":"1.0","dataset_version":"review_"+self.run_id,"run_id":self.run_id,
            "episode_id":item["episode_id"],"segment_ids":[],"purpose":"review","training_eligible":False,
            "code_sha256":self.state["code_sha256"],"parameters":c.parameters(),"frame_count":len(mapping),
            "files":files,"split":"review_only","ordering":"output_frame_ascending"}
        atomic_json(stage/"dataset_manifest.json",manifest)

    def finish_delivery(self):
        self.emit("999-complete","COMPLETE",self.state["output_dataset"])
        delivery = self.outbox.drain(attempts=3)
        report = verify_run(self.profile,self.run_dir)
        atomic_json(self.run_dir/"reports"/"verification.json",report)
        self.state["lineage_status"] = "verified" if report["passed"] else "pending"
        self.state["poc_success"] = report["passed"]
        self.save()
        return self.state | {"delivery":delivery}

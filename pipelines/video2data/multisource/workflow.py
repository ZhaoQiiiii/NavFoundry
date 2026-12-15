"""Config-selected media branches; each executed stage emits real lineage."""
import io
import json
from pathlib import Path
import shutil
import time
import uuid
import zipfile

from video2data.common.base.base_workflow import BaseWorkflow
from video2data.tasks.base import DroneTask
from video2data.common.lineage.client import Outbox, make_event, query_run, utc_now
from video2data.common.storage.local import atomic_json, atomic_bytes, canonical, digest, inventory, read_json, sha256, locked
from video2data.multisource.operators import register, quality_and_convert, align_source_modalities, import_annotations, export_rows, verify_export, write_once, json_once
from video2data.multisource.contracts import validate_bundle


def source_snapshot():
    base = Path(__file__).resolve().parents[2]
    paths = sorted(list((base / "video2data/multisource").glob("*.py")) + [
        base / "video2data/common/lineage/client.py", base / "video2data/common/storage/local.py"] +
        list((base / "video2data/schemas").glob("*-v2.*.json")))
    records = [{"path": p.relative_to(base).as_posix(), "sha256": sha256(p)} for p in paths]
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, record in zip(paths, records):
            entry = zipfile.ZipInfo(record["path"], (2020, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, path.read_bytes())
    return digest(records), records, payload.getvalue()


class PublicMediaWorkflow(BaseWorkflow):
    def __init__(self, config):
        self.settings = config
        if config["adapter"] not in {"image_semantics", "video_wm", "rgbd_geometry"}:
            raise ValueError("unknown_source_adapter")
        if config.get("annotation_source") not in {None, "spatialvid", "auair", "labelme"}:
            raise ValueError("unknown_source_annotation_importer")
        if config.get("annotation_source") == "spatialvid" and config["adapter"] != "video_wm":
            raise ValueError("spatialvid_requires_video_workflow")
        self.run_id = str(uuid.uuid4())
        self.root = Path(config["root"]).resolve()
        if self.root in {Path("/"), Path.home()}:
            raise ValueError("unsafe_processing_root")
        self.run_dir = self.root / "runs" / self.run_id
        super().__init__("public_media_workflow", config={})
        self.code_hash, self.code_files, self.code_zip = source_snapshot()

    def prepare_output(self):
        self.run_dir.mkdir(parents=True, exist_ok=False)

    def cleanup_temp(self):
        pass  # Checkpoints and the durable event outbox are not temporary data.

    def state_for(self, job, input_dataset, run_id=None, parent=None):
        state = {"run_id": run_id or str(uuid.uuid4()), "batch_id": self.settings["dataset_name"],
            "namespace": self.settings["namespace"], "job_name": job,
            "input_dataset": input_dataset, "code_sha256": self.code_hash,
            "parameters": self.settings.get("parameters", {}), "schema_base_url": self.settings["schema_base_url"],
            "stage": job.split(".")[-1], "parent_run_id": parent,
            "processing_status": "running", "training_eligible": False}
        if parent:
            state["parent_job"] = {"namespace": self.settings["namespace"],
                                   "name": f"{self.settings['adapter']}.workflow"}
        bundle = self.run_dir / "code_bundle.zip"
        if bundle.is_file():
            state["source_code_location"] = {"type": "archive", "url": bundle.as_uri()}
        return state

    def event(self, state, event_type, output=None):
        box = Outbox(self.run_dir / "outbox", self.settings["endpoint"])
        box.enqueue(make_event(state, event_type, output))
        return box.drain(attempts=1)

    def stage(self, name, input_dataset, function):
        state = self.state_for(f"{self.settings['adapter']}.{name}", input_dataset, parent=self.run_id)
        self.event(state, "START")
        began = time.monotonic()
        try:
            result = DroneTask(name, lambda _: function(), self.run_dir / "tasks" / name).run({})
            path = self.run_dir / "stages" / f"{name}.json"
            json_once(path, result)
            output_dataset = f"{self.settings['adapter']}_{name}_" + sha256(path)
            state.update(processing_status="succeeded", manifest_uri=path.as_uri(), manifest_sha256=sha256(path))
            self.event(state, "COMPLETE", output_dataset)
            self.history.append({"stage": name, "run_id": state["run_id"], "job_name": state["job_name"],
                "input_dataset": input_dataset, "output_dataset": output_dataset,
                "manifest_uri": path.as_uri(), "manifest_sha256": sha256(path), "seconds": time.monotonic() - began})
            atomic_json(self.run_dir / "stage_history.json", self.history)
            return result, output_dataset
        except Exception:
            state["processing_status"] = "failed"
            self.event(state, "FAIL")
            raise

    def run_tasks(self):
        c = self.settings
        self.history = []
        source_identity = digest([{k: row[k] for k in ("sha256", "source_url", "source_version")} for row in c["inputs"]])
        source_dataset = "source_" + source_identity
        state = self.state_for(f"{c['adapter']}.workflow", source_dataset, run_id=self.run_id)
        atomic_json(self.run_dir / "config.json", c)
        atomic_json(self.run_dir / "code_manifest.json", self.code_files)
        atomic_bytes(self.run_dir / "code_bundle.zip", self.code_zip)
        state["source_code_location"] = {"type": "archive", "url": (self.run_dir / "code_bundle.zip").as_uri()}
        self.event(state, "START")
        try:
            registration, node = self.stage("acquisition", source_dataset, lambda: register(c))
            items, node = self.stage("processing_conversion", node, lambda: [quality_and_convert(item,
                self.run_dir / "products", c["adapter"], c.get("parameters", {})) for item in registration["items"]])
            if not any(item["is_valid"] for item in items):
                raise ValueError("no_readable_samples_after_quality_gate")
            # This stage records explicit applicability; it does not label a
            # static picture as a temporal flight Episode or invent an action.
            items, node = self.stage("alignment_segmentation", node, lambda:
                align_source_modalities(items, registration["assets"], self.run_dir / "products", c["adapter"]))
            if c.get("annotation_source") == "spatialvid":
                from video2data.multisource.spatialvid import import_spatialvid
                annotation_function = lambda: import_spatialvid(items, registration["assets"], self.run_dir / "products")
            elif c.get("annotation_source") == "auair":
                from video2data.multisource.auair_import import import_auair
                annotation_function = lambda: import_auair(items, registration["assets"], self.run_dir / "products")
            elif c.get("annotation_source") == "labelme":
                from video2data.multisource.labelme_import import import_labelme
                annotation_function = lambda: import_labelme(items, registration["assets"], self.run_dir / "products")
            else:
                annotation_function = lambda: import_annotations(items, registration["assets"])
            items, node = self.stage("annotation_availability", node, annotation_function)
            final = self.root / "published" / self.run_id
            stage = self.run_dir / "publication"
            stage.mkdir()
            shutil.copytree(self.run_dir / "products", stage / "media")
            output_items = []
            for item in items:
                output = dict(item)
                for key in ("exported_media", "preview"):
                    if key in output:
                        relative = Path(output[key]).relative_to(self.run_dir / "products")
                        output[key] = str(stage / "media" / relative)
                output_items.append(output)
            json_once(stage / "asset_manifest.json", {"schema_version": "multisource-1.0", "assets": registration["assets"]})
            grouped = {}
            for item in items:
                grouped.setdefault(item["episode_id"], []).append(item)
            episodes = []
            for episode_id, observations in sorted(grouped.items()):
                episodes.append({**observations[0], "episode_id": episode_id,
                    "source_asset_ids": [row["source_asset_id"] for row in observations],
                    "observations": observations,
                    "association": "official_source_episode_key" if (c["adapter"] == "rgbd_geometry" or
                        c.get("episode_grouping") == "source_episode_key") else "single_media_observation"})
            json_once(stage / "episode_manifest.json", {"schema_version": "multisource-1.0", "episodes": episodes})
            segments = [dict(item["segmentation_info"], episode_id=item["episode_id"], run_id=self.run_id)
                        for item in items if item.get("segmentation_info", {}).get("status") == "passed"]
            json_once(stage / "segment_manifest.json", {"schema_version": "multisource-1.0", "segments": segments,
                "not_applicable_episode_ids": [item["episode_id"] for item in items if item.get("segmentation_info", {}).get("status") == "not_applicable"]})
            for name in ("code_manifest.json", "code_bundle.zip"):
                write_once(stage / name, (self.run_dir / name).read_bytes())
            payload = export_rows(output_items, stage)
            write_once(stage / "samples.jsonl", payload)
            # Two independent export folders, byte-comparison, no extra run.
            for name in ("export_a", "export_b"):
                write_once(self.run_dir / name / "samples.jsonl", export_rows(output_items, stage))
            if (self.run_dir / "export_a/samples.jsonl").read_bytes() != (self.run_dir / "export_b/samples.jsonl").read_bytes():
                raise ValueError("non_deterministic_export")
            json_once(stage / "quality_report.json", {"sample_count": len(items), "readable": sum(item["is_valid"] for item in items),
                "purpose": "pipeline_review", "training_eligible": False, "annotation_model_called": False,
                "rights_status": c.get("rights_status", "needs_review"), "not_executed": ["vlm_caption", "pose_estimation", "action_annotation", "safety_annotation", "training"],
                "validation_scope": "readability_and_source_specific_conversion_not_business_semantic_acceptance"})
            dataset = {"schema_version": "multisource-1.0", "dataset_version": "review_" + self.run_id,
                "run_id": self.run_id, "source_dataset": c["dataset_name"], "adapter": c["adapter"],
                "code_sha256": self.code_hash, "parameters": c.get("parameters", {}),
                "episode_ids": sorted(grouped), "segment_ids": [row["segment_id"] for row in segments],
                "split": "review_only", "ordering": "sample_id_ascending", "training_eligible": False,
                "sample_manifest_sha256": sha256(stage / "samples.jsonl"), "files": inventory(stage)}
            validate_bundle(read_json(stage / "asset_manifest.json"), read_json(stage / "episode_manifest.json"),
                            read_json(stage / "segment_manifest.json"), dataset)
            json_once(stage / "dataset_manifest.json", dataset)
            verification = verify_export(stage)
            final.parent.mkdir(exist_ok=True)
            stage.rename(final)
            state.update(stage="published", processing_status="succeeded", manifest_uri=(final / "dataset_manifest.json").as_uri(),
                         manifest_sha256=sha256(final / "dataset_manifest.json"))
            # Counts refer only to the independently re-read immutable publication
            # inventory; do not label frames/chunks as business samples.
            published_files = inventory(final)
            state["output_statistics"] = {"fileCount": len(published_files),
                                          "size": sum(row["size"] for row in published_files)}
            state["dataset_version"] = "sha256:" + state["manifest_sha256"]
            freeze_run = self.state_for(f"{c['adapter']}.freeze_export", node, parent=self.run_id)
            self.event(freeze_run, "START")
            freeze_run.update(stage="published", processing_status="succeeded", manifest_uri=state["manifest_uri"], manifest_sha256=state["manifest_sha256"])
            freeze_run.update(output_statistics=state["output_statistics"], dataset_version=state["dataset_version"])
            self.event(freeze_run, "COMPLETE", dataset["dataset_version"])
            self.history.append({"stage": "freeze_export", "run_id": freeze_run["run_id"], "job_name": freeze_run["job_name"],
                "input_dataset": node, "output_dataset": dataset["dataset_version"], "manifest_uri": state["manifest_uri"],
                "manifest_sha256": state["manifest_sha256"]})
            self.event(state, "COMPLETE", dataset["dataset_version"])
            stage_runs = [query_run(c["endpoint"], row["run_id"]) for row in self.history]
            root_run = query_run(c["endpoint"], self.run_id)
            pairs_ok = all(run["state"] == "COMPLETED" and
                any(v["datasetVersionId"]["name"] == row["input_dataset"] for v in run["inputDatasetVersions"]) and
                any(v["datasetVersionId"]["name"] == row["output_dataset"] for v in run["outputDatasetVersions"])
                for run, row in zip(stage_runs, self.history))
            pending = Outbox(self.run_dir / "outbox", c["endpoint"]).pending
            report = {"passed": verification["passed"] and pairs_ok and root_run["state"] == "COMPLETED" and pending == 0,
                "run_id": self.run_id, "dataset_version": dataset["dataset_version"], "adapter": c["adapter"],
                "dataset_name": c["dataset_name"], "namespace": c["namespace"], "job_name": state["job_name"],
                "published_path": str(final), "file_verification": verify_export(final),
                "deterministic_export": True, "lineage_run_pairs_verified": pairs_ok, "pending_events": pending,
                "stage_history": self.history, "training_eligible": False, "checked_at": utc_now()}
            atomic_json(self.run_dir / "reports/verification.json", report)
            atomic_json(self.run_dir / "state.json", state | report)
            atomic_json(self.root / "latest.json", report)
            return report
        except Exception:
            if state["processing_status"] == "succeeded":
                state.update(lineage_status="pending", passed=False,
                    published_path=str(self.root / "published" / self.run_id))
                atomic_json(self.run_dir / "state.json", state)
                return state
            state["processing_status"] = "failed"
            self.event(state, "FAIL")
            atomic_json(self.run_dir / "state.json", state)
            raise

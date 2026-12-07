"""Import existing generated videos using the existing workflow and lineage layer.

No generation/model endpoint is called. Reviews are explicitly AI observations,
not human acceptance, action truth, or training admission.
"""
import argparse
from collections import Counter
from fractions import Fraction
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid
import zipfile

from video2data.common.lineage.client import Outbox, clean_error, make_event, query_dataset_version, query_run, utc_now
from video2data.common.storage.local import atomic_bytes, atomic_json, canonical, check_files, digest, inventory, locked, read_json, safe_child, sha256
from video2data.multisource.operators import validate_frame_pts, write_once, json_once
from video2data.multisource.workflow import PublicMediaWorkflow
from video2data.tasks.base import DroneTask

VERSION = "minimax-existing-import-1.0.0"
NAMES = {
    "workflow": "存量合成视频检查流程",
    "import_existing": "01_导入视频和生成记录",
    "quality_check": "02_完整解码和时间轴质检",
    "review_import": "03_关联AI抽帧初审_非人工验收",
    "freeze_review": "04_冻结检查清单_非训练集",
}
SKIPPED = [
    {"name": "重新生成视频", "status": "not_run", "reason": "只导入现有产物，未调用 Qwen / MiniMax"},
    {"name": "Pi3 / 位姿估计", "status": "not_run", "reason": "没有轨迹推理；不提供米制轨迹或动作真值"},
    {"name": "自动语义重标注", "status": "not_run", "reason": "未调用 VLM 服务，保留原指令与 AI 初审的区别"},
    {"name": "任务切分与训练窗口", "status": "not_run", "reason": "原字节保留完整视频，不截前 4 秒、不裁尾"},
    {"name": "人工最终复核", "status": "pending", "reason": "AI 初审不是人工验收；确认后另存版本，不修改冻结文件"},
    {"name": "训练 / TOS 上云", "status": "not_run", "reason": "检查集仅在现有服务器磁盘发布，training_eligible=false"},
]


def checked(command):
    p = subprocess.run(command, capture_output=True, timeout=120)
    if p.returncode:
        raise ValueError("media_command_failed")
    return p.stdout


def source_bundle():
    base = Path(__file__).resolve().parents[2]
    paths = sorted(set(
        list((base / "video2data/common").rglob("*.py")) +
        list((base / "video2data/core").glob("*.py")) +
        list((base / "video2data/multisource").glob("*.py")) +
        list((base / "video2data/multisource").glob("*.html")) +
        [base / "video2data/tasks/base.py", base / "video2data/review_server.py",
         base / "video2data/__init__.py", base / "video2data/tasks/__init__.py"] +
        list((base / "video2data/schemas").glob("*-v2.*.json"))
    ))
    records = [{"path": p.relative_to(base).as_posix(), "sha256": sha256(p)} for p in paths]
    buff = io.BytesIO()
    with zipfile.ZipFile(buff, "w", zipfile.ZIP_DEFLATED) as archive:
        for p, record in zip(paths, records):
            info = zipfile.ZipInfo(record["path"], (2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, p.read_bytes())
    return digest(records), records, buff.getvalue()


def validate_sources(config):
    rows = config["inputs"]
    if not 1 <= len(rows) <= 16:
        raise ValueError("bounded_import_requires_1_to_16_videos")
    seen = set()
    for row in rows:
        sid = row["sample_id"]
        if not re.fullmatch(r"[a-z0-9_]{1,120}", sid) or sid in seen:
            raise ValueError("invalid_or_duplicate_sample_id")
        seen.add(sid)
        path = Path(row["path"])
        if path.is_symlink() or not path.is_file() or path.resolve().is_relative_to(Path(config["root"]).resolve()):
            raise ValueError("unsafe_input")
        if sha256(path) != row["sha256"]:
            raise ValueError("source_sha256_mismatch")
        if not row.get("generation_id") or not row.get("video_prompt"):
            raise ValueError("missing_generation_record")
        review = row["ai_review"]
        if review["video_sha256"] != row["sha256"] or review["generation_id"] != row["generation_id"]:
            raise ValueError("stale_review")
        if review.get("reviewer_type") != "ai" or review.get("full_video_watched") is not False:
            raise ValueError("ai_review_cannot_claim_human_or_full_video_acceptance")
        if review["recommendation"] not in {"keep_candidate", "needs_review", "reject_candidate"}:
            raise ValueError("invalid_review_recommendation")
        if not review.get("observations") or len(review.get("frame_indices", [])) != 16:
            raise ValueError("review_evidence_required")
    return rows


def inspect_video(row, products):
    folder = products / "media" / row["sample_id"]
    folder.mkdir(parents=True)
    target = folder / "video.mp4"
    shutil.copyfile(row["path"], target)
    if sha256(target) != row["sha256"]:
        raise ValueError("publication_copy_mismatch")
    result = dict(row)
    result["media"] = f"media/{row['sample_id']}/video.mp4"
    result["training_eligible"] = False
    result["human_review_status"] = "pending"
    result["motion_ground_truth"] = None
    result["quality"] = {"status": "failed", "checks": {}, "errors": []}
    try:
        stream = json.loads(checked([
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames,duration",
            "-of", "json", str(target)
        ]))["streams"][0]
        decode = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(target),
                                 "-map", "0:v:0", "-f", "null", "-"],
                                capture_output=True, timeout=120)
        frames = json.loads(checked(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                     "-show_frames", "-show_entries",
                                     "frame=best_effort_timestamp_time", "-of", "json", str(target)]))["frames"]
        pts = validate_frame_pts(frames)
        cfg, spec = row["generation_config"], row["spec"]
        checks = {
            "sha256_matches_source": sha256(target) == row["sha256"],
            "full_decode": decode.returncode == 0 and not decode.stderr.strip(),
            "width_matches_record": stream["width"] == cfg["width"],
            "height_matches_record": stream["height"] == cfg["height"],
            "fps_matches_record": abs(float(Fraction(stream["avg_frame_rate"])) - cfg["fps"]) < 1e-5,
            "frame_count_matches_record": int(stream["nb_read_frames"]) == spec["num_frames"] == len(pts),
            "duration_matches_record": abs(float(stream["duration"]) - spec["num_frames"] / cfg["fps"]) <= 1 / cfg["fps"] + .001,
            "pts_strictly_increasing": True,
        }
        result["quality"] = {"status": "passed" if all(checks.values()) else "rejected",
                             "checks": checks, "stream": stream,
                             "errors": [key for key, value in checks.items() if not value],
                             "scope": "file_integrity_and_record_consistency_not_action_correctness"}
        mapping = [{"output_frame_index": p["source_frame_index"],
                    "source_frame_index": p["source_frame_index"],
                    "source_pts_seconds": p["source_pts_seconds"],
                    "source_asset_id": row["asset_id"], "generation_id": row["generation_id"],
                    "mapping_method": "identical_video_bytes_no_resampling"} for p in pts]
        write_once(folder / "frame_mapping.jsonl", b"".join(canonical(p) + b"\n" for p in mapping))
        indices = [round(i * (len(pts) - 1) / 15) for i in range(16)]
        if row["ai_review"]["frame_indices"] != indices:
            raise ValueError("review_frame_indices_mismatch")
        selection = "+".join(f"eq(n\\,{i})" for i in indices)
        checked(["ffmpeg", "-v", "error", "-i", str(target), "-vf",
                 f"select={selection},scale=384:-2,tile=4x4:padding=3:margin=3",
                 "-frames:v", "1", "-q:v", "2", "-y", str(folder / "timeline16.jpg")])
        checked(["ffmpeg", "-v", "error", "-i", str(target), "-frames:v", "1",
                 "-q:v", "2", "-y", str(folder / "poster.jpg")])
        result.update(mapping=f"media/{row['sample_id']}/frame_mapping.jsonl",
                      contact_sheet=f"media/{row['sample_id']}/timeline16.jpg",
                      poster=f"media/{row['sample_id']}/poster.jpg")
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
        result["quality"] = {"status": "rejected", "checks": {}, "errors": [type(exc).__name__],
                             "scope": "file_check_failed_sample_isolated"}
    return result


class GeneratedVideoWorkflow(PublicMediaWorkflow):
    def __init__(self, config):
        config = dict(config, adapter="video_wm", annotation_source=None,
                      schema_base_url="http://127.0.0.1/unused")
        validate_sources(config)
        super().__init__(config)
        self.code_hash, self.code_files, self.code_zip = source_bundle()

    def state_for(self, job, input_dataset, run_id=None, parent=None):
        key = job.split(".")[-1]
        state = super().state_for(job, input_dataset, run_id, parent)
        state["job_name"] = "minimax_existing." + NAMES.get(key, key)
        if parent:
            state["parent_job"]["name"] = "minimax_existing." + NAMES["workflow"]
        return state

    def stage(self, name, input_dataset, function):
        if name != "freeze_review":
            return super().stage(name, input_dataset, function)
        # Publish the same final Dataset from the stage and parent Run so the
        # final node links back through every real processing stage.
        state = self.state_for("video_wm.freeze_review", input_dataset, parent=self.run_id)
        self.event(state, "START")
        began = time.monotonic()
        try:
            result = DroneTask(name, lambda _: function(), self.run_dir / "tasks" / name).run({})
            manifest = Path(result["published_path"]) / "dataset_manifest.json"
            state.update(processing_status="succeeded", manifest_uri=manifest.as_uri(),
                         manifest_sha256=result["manifest_sha256"])
            self.event(state, "COMPLETE", result["dataset_version"])
            self.history.append({"stage": name, "run_id": state["run_id"], "job_name": state["job_name"],
                "input_dataset": input_dataset, "output_dataset": result["dataset_version"],
                "manifest_uri": state["manifest_uri"], "manifest_sha256": result["manifest_sha256"],
                "seconds": time.monotonic() - began})
            atomic_json(self.run_dir / "stage_history.json", self.history)
            return result, result["dataset_version"]
        except Exception:
            state["processing_status"] = "failed"
            self.event(state, "FAIL")
            raise

    def run_tasks(self):
        self.history = []
        c = self.settings
        root_state = self.state_for("video_wm.workflow",
            "历史生成视频与记录_" + digest(c["inputs"]), run_id=self.run_id)
        atomic_json(self.run_dir / "config.json", c)
        atomic_json(self.run_dir / "code_manifest.json", self.code_files)
        atomic_bytes(self.run_dir / "code_bundle.zip", self.code_zip)
        root_state["source_code_location"] = {"type": "archive", "url": (self.run_dir / "code_bundle.zip").as_uri()}
        self.event(root_state, "START")
        products = self.run_dir / "publication"
        products.mkdir()
        try:
            def acquire():
                return [dict(row, asset_id="asset_" + row["sha256"],
                             episode_id="synthetic_episode_" + digest([row["generation_id"], row["sha256"]]),
                             source_record_sha256=digest({k: v for k, v in row.items() if k != "ai_review"}),
                             data_source="synthetic_t2v",
                             upstream_execution="external_history_imported_not_rerun",
                             generation_code_version="not_verified",
                             model_weight_hash="not_provided",
                             rights_status="needs_review",
                             is_valid=True) for row in validate_sources(c)]
            rows, node = self.stage("import_existing", root_state["input_dataset"], acquire)
            rows, node = self.stage("quality_check", node, lambda: [inspect_video(r, products) for r in rows])
            def review():
                reviewed = []
                for row in rows:
                    r = dict(row, is_valid=row["quality"]["status"] == "passed",
                             review_status="needs_human_confirmation",
                             review_method="import_previous_codex_16_frame_visual_triage",
                             review_decision=row["ai_review"]["recommendation"])
                    if not r["is_valid"]:
                        r.update(review_status="file_rejected", review_decision="reject_candidate")
                    reviewed.append(r)
                return reviewed
            rows, node = self.stage("review_import", node, review)
            final = self.root / "published" / self.run_id
            dataset_name = f"检查集_{len(rows)}条存量视频_" + self.run_id
            def freeze():
                assets = [{"asset_id": r["asset_id"], "source_uri": Path(r["path"]).resolve().as_uri(),
                           "origin_uri": r["origin_uri"], "sha256": r["sha256"],
                           "size": Path(r["path"]).stat().st_size, "readonly": True,
                           "generation_id": r["generation_id"], "source_record_sha256": r["source_record_sha256"]}
                          for r in rows]
                json_once(products / "asset_manifest.json", {"schema_version": VERSION, "assets": assets})
                json_once(products / "episode_manifest.json", {"schema_version": VERSION, "episodes": [
                    {"episode_id": r["episode_id"], "source_asset_id": r["asset_id"],
                     "sample_id": r["sample_id"], "type": "synthetic_video_not_real_flight",
                     "mission_id": None, "training_eligible": False} for r in rows]})
                json_once(products / "segment_manifest.json", {"schema_version": VERSION, "segments": [],
                           "status": "not_run", "reason": "no_action_segmentation_or_training_clipping"})
                payload = b"".join(canonical(r) + b"\n" for r in sorted(rows, key=lambda r: r["sample_id"]))
                write_once(products / "samples.jsonl", payload)
                json_once(products / "source_records.json", c["inputs"])
                json_once(products / "quality_report.json", {
                    "sample_count": len(rows), "file_passed": sum(r["is_valid"] for r in rows),
                    "ai_review_records_imported": len(rows), "human_reviewed": 0,
                    "recommendations": dict(Counter(r["review_decision"] for r in rows)),
                    "not_executed": SKIPPED, "training_eligible": False})
                json_once(products / "parameters.json", c["parameters"])
                write_once(products / "code_bundle.zip", self.code_zip)
                json_once(products / "code_manifest.json", self.code_files)
                dataset = {"schema_version": VERSION, "dataset_version": dataset_name,
                    "run_id": self.run_id, "namespace": c["namespace"], "job_name": root_state["job_name"],
                    "code_sha256": self.code_hash, "operator_version": VERSION,
                    "parameters_sha256": digest(c["parameters"]), "split": "review_only",
                    "training_eligible": False, "sample_count": len(rows),
                    "sample_ids": sorted(r["sample_id"] for r in rows),
                    "sample_manifest_sha256": sha256(products / "samples.jsonl"),
                    "files": inventory(products), "created_at": utc_now()}
                json_once(products / "dataset_manifest.json", dataset)
                check_files(products, dataset["files"])
                final.parent.mkdir(parents=True, exist_ok=True)
                products.rename(final)
                return {"published_path": str(final), "dataset_version": dataset_name,
                        "manifest_sha256": sha256(final / "dataset_manifest.json")}
            frozen, _ = self.stage("freeze_review", node, freeze)
            root_state.update(processing_status="succeeded", stage="published",
                manifest_uri=(final / "dataset_manifest.json").as_uri(),
                manifest_sha256=frozen["manifest_sha256"], output_dataset=dataset_name,
                published_path=str(final), publication_status="published", lineage_status="pending")
            self.event(root_state, "COMPLETE", dataset_name)
            atomic_json(self.run_dir / "state.json", root_state)
            atomic_json(self.root / "latest.json", {"run_id": self.run_id})
            return verify(self.root, self.run_id)
        except Exception as exc:
            if root_state["processing_status"] != "succeeded":
                root_state.update(processing_status="failed", error_code="import_pipeline_failed",
                                  error=clean_error(exc))
                self.event(root_state, "FAIL")
            atomic_json(self.run_dir / "state.json", root_state)
            raise


def read_rows(root, run_id):
    rid = str(uuid.UUID(run_id))
    folder = Path(root) / "published" / rid
    return folder, [json.loads(s) for s in (folder / "samples.jsonl").read_text().splitlines()]


def verify(root, run_id):
    """Re-read bytes, source copies and exact receiver Runs, not the success flag."""
    root = Path(root)
    run_dir = root / "runs" / str(uuid.UUID(run_id))
    c = read_json(run_dir / "config.json")
    folder, rows = read_rows(root, run_id)
    manifest = read_json(folder / "dataset_manifest.json")
    check_files(folder, manifest["files"])
    if manifest["sample_manifest_sha256"] != sha256(folder / "samples.jsonl"):
        raise ValueError("sample_manifest_digest_mismatch")
    if sorted(r["sample_id"] for r in rows) != manifest["sample_ids"] or len(rows) != manifest["sample_count"]:
        raise ValueError("membership_mismatch")
    code = read_json(folder / "code_manifest.json")
    with zipfile.ZipFile(folder / "code_bundle.zip") as archive:
        import hashlib
        if any(hashlib.sha256(archive.read(r["path"])).hexdigest() != r["sha256"] for r in code):
            raise ValueError("code_bundle_mismatch")
    if digest(code) != manifest["code_sha256"]:
        raise ValueError("code_manifest_mismatch")
    for row in rows:
        if sha256(row["path"]) != row["sha256"] or sha256(safe_child(folder, row["media"])) != row["sha256"]:
            raise ValueError("source_or_media_hash_mismatch")
        if row["training_eligible"] or row["motion_ground_truth"] is not None:
            raise ValueError("unsupported_training_or_motion_claim")
        if row.get("mapping"):
            mapping = [json.loads(s) for s in safe_child(folder, row["mapping"]).read_text().splitlines()]
            stream = json.loads(checked(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_frames", "-of", "json", str(safe_child(folder, row["media"]))]))["streams"][0]
            actual = validate_frame_pts(json.loads(checked(["ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_frames", "-show_entries", "frame=best_effort_timestamp_time", "-of", "json",
                str(safe_child(folder, row["media"]))]))["frames"])
            if len(mapping) != int(stream["nb_read_frames"]) or len(mapping) != len(actual):
                raise ValueError("frame_mapping_incomplete")
            for i, (m, pts) in enumerate(zip(mapping, actual)):
                if (m["source_frame_index"] != i or m["output_frame_index"] != i or
                    m["source_asset_id"] != row["asset_id"] or m["generation_id"] != row["generation_id"] or
                    m["source_pts_seconds"] != pts["source_pts_seconds"]):
                    raise ValueError("frame_mapping_mismatch")
    box = Outbox(run_dir / "outbox", c["endpoint"])
    delivery = box.drain(attempts=1)
    evidence, error = [], None
    try:
        state = read_json(run_dir / "state.json")
        history = read_json(run_dir / "stage_history.json")
        checks = history + [{"run_id": run_id, "input_dataset": state["input_dataset"],
            "output_dataset": manifest["dataset_version"], "manifest_sha256": sha256(folder / "dataset_manifest.json"),
            "manifest_uri": (folder / "dataset_manifest.json").as_uri()}]
        for row in checks:
            received = query_run(c["endpoint"], row["run_id"])
            inputs = [r["datasetVersionId"]["name"] for r in received.get("inputDatasetVersions", [])]
            outputs = [r["datasetVersionId"] for r in received.get("outputDatasetVersions", [])
                       if r["datasetVersionId"]["name"] == row["output_dataset"]
                       and r["datasetVersionId"]["namespace"] == c["namespace"]]
            if received["state"] != "COMPLETED" or row["input_dataset"] not in inputs or len(outputs) != 1:
                raise ValueError("exact_run_io_not_verified")
            facets = query_dataset_version(c["endpoint"], outputs[0]).get("facets", {})
            got = facets.get("drone_manifest", {})
            if got.get("manifest_sha256") != row["manifest_sha256"] or got.get("manifest_uri") != row["manifest_uri"]:
                raise ValueError("receiver_manifest_mismatch")
            evidence.append({"run_id": row["run_id"], "state": received["state"],
                             "input": row["input_dataset"], "output": row["output_dataset"],
                             "manifest_hash_verified": True})
    except Exception as exc:
        error = clean_error(exc)
    report = {"run_id": run_id, "passed": len(evidence) == 5 and delivery["pending"] == 0 and error is None,
        "file_verification": "passed", "source_copies_verified": len(rows), "frame_mappings_verified": len(rows),
        "lineage_runs_verified": evidence, "pending_events": delivery["pending"], "lineage_error": error,
        "sample_count": len(rows), "training_eligible": False, "checked_at": utc_now()}
    atomic_json(run_dir / "reports/verification.json", report)
    state = read_json(run_dir / "state.json")
    state["lineage_status"] = "passed" if report["passed"] else "pending"
    atomic_json(run_dir / "state.json", state)
    return report


def save_human_review(root, run_id, payload):
    """Append a new review artifact and Run; never rewrite the frozen dataset."""
    folder, rows = read_rows(root, run_id)
    row = next((r for r in rows if r["sample_id"] == payload.get("sample_id")), None)
    if row is None:
        raise ValueError("unknown_sample")
    if payload.get("decision") not in {"keep_candidate", "reject_candidate", "needs_review"}:
        raise ValueError("invalid_decision")
    if payload.get("watched_full_video") is not True:
        raise ValueError("watch_full_video_required")
    for key in ("reviewer", "reason"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > (80 if key == "reviewer" else 2000):
            raise ValueError("reviewer_and_reason_required")
    rid = str(uuid.uuid4())
    root = Path(root)
    c = read_json(root / "runs" / run_id / "config.json")
    manifest = read_json(folder / "dataset_manifest.json")
    path = root / "reviews" / run_id / (rid + ".json")
    record = {k: payload[k].strip() if isinstance(payload[k], str) else payload[k]
              for k in ("sample_id", "reviewer", "reason", "decision", "watched_full_video")}
    record.update(review_id=rid, run_id=rid, source_run_id=run_id, reviewer_type="human_self_reported",
        identity_verified=False, generation_id=row["generation_id"], video_sha256=row["sha256"],
        created_at=utc_now(), training_eligible=False, automatic_label_rewrite=False)
    with locked(root / "reviews" / run_id / ".lock"):
        json_once(path, record)
        state = {"run_id": rid, "namespace": c["namespace"],
            "job_name": "minimax_existing.人工复核记录", "batch_id": c["dataset_name"],
            "input_dataset": manifest["dataset_version"], "parameters": {"review_sha256": sha256(path)},
            "code_sha256": manifest["code_sha256"], "stage": "human_review",
            "processing_status": "running", "training_eligible": False,
            "parent_run_id": run_id, "parent_job": {"namespace": c["namespace"], "name": manifest["job_name"]},
            "source_code_location": {"type": "archive", "url": (folder / "code_bundle.zip").as_uri()}}
        box = Outbox(root / "reviews" / run_id / rid / "outbox", c["endpoint"])
        box.enqueue(make_event(state, "START"))
        state.update(processing_status="succeeded", manifest_uri=path.resolve().as_uri(),
                     manifest_sha256=sha256(path))
        box.enqueue(make_event(state, "COMPLETE", "人工复核_" + rid))
        delivery = box.drain(attempts=1)
        return {"review": record, "lineage_delivery": delivery}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "verify", "replay-lineage"])
    p.add_argument("--config", required=True)
    p.add_argument("--run-id")
    args = p.parse_args()
    c = read_json(args.config)
    if args.command == "run":
        result = GeneratedVideoWorkflow(c).run()
    else:
        rid = args.run_id or read_json(Path(c["root"]) / "latest.json")["run_id"]
        if args.command == "replay-lineage":
            Outbox(Path(c["root"]) / "runs" / rid / "outbox", c["endpoint"]).drain()
            for outbox in (Path(c["root"]) / "reviews" / rid).glob("*/outbox"):
                Outbox(outbox, c["endpoint"]).drain()
        result = verify(c["root"], rid)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())

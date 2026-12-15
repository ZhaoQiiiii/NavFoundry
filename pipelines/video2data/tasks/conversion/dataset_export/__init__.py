"""冻结发布：把已经完成的结果整理为只读 review 版本。

先在 staging 目录复制产物、写各类 Manifest 和输出包，校验合同后再整体改名。
同一结果复用同一版本；人工修改产生新版本，不覆盖已有发布物。
文件、AI 筛选、人工意见、训练准入分别记录；review 包不是已验收训练集。
"""

import json


import shutil

import uuid


from pathlib import Path


from video2data.common.storage.local import atomic_bytes, atomic_json, canonical, check_files, digest, inventory, read_json, sha256

from video2data.common.version import VERSION

from video2data.tasks.processing.filter.media_quality_filter.scene_refinement import (
    effective_quality,
)
from video2data.tasks.alignment.camera_pose_estimate import shared as models
from video2data.tasks.annotation.vlm_caption import local_endpoint, parse_annotation
models.local_endpoint = local_endpoint
models.parse_annotation = parse_annotation


def publish(root, run_id, rows=None, config=None, history=None, code_hash=None):
    root = Path(root)
    run = root / "runs" / str(uuid.UUID(run_id))
    rows = rows or read_json(run / "results.json")
    config = config or read_json(run / "config.json")
    history = history or read_json(run / "stage_history.json")
    code_hash = code_hash or read_json(run / "identity.json")["code_sha256"]
    reviews = sorted((root / "reviews" / run_id).glob("*.json"))
    review_records = [read_json(p) for p in reviews]
    version = "review_"+digest([run_id, digest(rows), review_records])[:32]
    final = root / "published" / version
    receipt = run / "publications" / (version+".json")
    if receipt.exists():
        saved = read_json(receipt)
        check_files(final, read_json(final / "dataset_manifest.json")["files"])
        return saved
    if not final.exists():
        stage = root / "staging" / str(uuid.uuid4())
        stage.mkdir(parents=True)
        shutil.copytree(run / "artifacts",stage / "artifacts")
        for name in ("code_bundle.zip","code_manifest.json","duplicates.json","environment.json"):
            shutil.copyfile(run/name,stage/name)
        if (run/"upstream.json").exists():shutil.copyfile(run/"upstream.json",stage/"upstream.json")
        if (run/"runtime").exists():shutil.copytree(run/"runtime",stage/"runtime")
        for name in ("qwen","vipe","pi3"):
            lock=config.get(name,{}).get("weights_manifest")
            if lock and Path(lock).exists():
                atomic_json(stage/(name+"_weights_manifest.json"),read_json(lock))
        frozen = json.loads(json.dumps(rows))
        decisions = {r["sample_id"]:r for r in review_records if r["reviewer_type"] == "human"}
        for row in frozen:
            decision = decisions.get(row["sample_id"], {}).get("decision", "pending")
            row["human_review_status"] = decision
            if decisions.get(row["sample_id"],{}).get("caption"):
                row["human_caption"] = decisions[row["sample_id"]]["caption"]
            row["is_valid"] = row["register"]["execution"] == "succeeded" and row["quality"].get("readable",False)
            row["invalid_reason"] = [] if row["is_valid"] else row["quality"].get("reasons") or [row["quality"].get("reason","unreadable_source")]
            effective = effective_quality(row["quality"], row.get("analysis") or {})
            row["quality_info"] = {k:effective.get(k) for k in ("status","readable","frame_count","anomalies","hard_boundaries","thresholds")}
            row["quality_info"]["raw_anomalies"] = effective.get("raw_anomalies")
            row["quality_info"]["quality_refinement"] = effective.get("quality_refinement")
            row["disposition"] = "rejected" if not row["is_valid"] or decision == "reject" else "candidate" if decision == "keep" else "needs_review"
            row["usage_eligibility"] = {"video_wm":"blocked", "geometry_wm":"blocked", "action_wma":"blocked", "review":"passed" if row["register"]["execution"] == "succeeded" else "rejected"}
        from .media_bundle import export_bundles
        export_bundles(stage,frozen,version)
        payload = b"".join(canonical(row)+b"\n" for row in sorted(frozen,key=lambda r:r["sample_id"]))
        atomic_bytes(stage / "samples.jsonl",payload)
        atomic_json(stage / "reviews.json",review_records)
        atomic_json(stage / "stage_history.json",history)
        atomic_json(stage / "parameters.json",config)
        assets = [a for row in rows for a in row["register"].get("assets",[])]
        atomic_json(stage / "asset_manifest.json",{"schema_version":VERSION,"assets":assets})
        atomic_json(stage / "episode_manifest.json",{"schema_version":VERSION,"episodes":[
            {"episode_id":r["episode_id"],"asset_id":r["asset_id"],"sample_id":r["sample_id"],"type":"video_observation_not_physical_flight"} for r in rows]})
        atomic_json(stage / "segment_manifest.json",{"schema_version":VERSION,"segments":[
            s | {"episode_id":r["episode_id"],"sample_id":r["sample_id"]} for r in rows for s in r["segments"].get("segments",[])]})
        from video2data.framework.catalog import build_catalog
        atomic_json(stage / "catalog_manifest.json", build_catalog(frozen, version, run_id))
        atomic_json(stage / "dataset_manifest.json",dict(schema_version=VERSION,dataset_version=version,
            run_id=run_id,namespace=config["namespace"],sample_ids=sorted(r["sample_id"] for r in rows),
            purpose="review",training_eligible=False,code_sha256=code_hash,
            execution_mode=config.get("execution_mode","full_pipeline"),upstream=config.get("upstream"),
            human_reviewed=sum(d["decision"] in {"keep","reject"} for d in decisions.values()),
            sample_manifest_sha256=sha256(stage/"samples.jsonl"),files=inventory(stage)))
        from video2data.common.contracts.manifest import validate_manifest
        for contract in ('asset','episode','segment','dataset'):
            validate_manifest(contract,read_json(stage/(contract+'_manifest.json')))
        final.parent.mkdir(parents=True,exist_ok=True)
        stage.rename(final)
    manifest = final / "dataset_manifest.json"
    result = dict(dataset_version=version,manifest_uri=manifest.as_uri(),manifest_sha256=sha256(manifest),
                  published_path=str(final),publication_run_id=str(uuid.uuid4()))
    # Keep first publication immutable; later publications have separate receipts.
    atomic_json(receipt,result)
    if not (run / "publication.json").exists():
        atomic_json(run / "publication.json",result)
    return result


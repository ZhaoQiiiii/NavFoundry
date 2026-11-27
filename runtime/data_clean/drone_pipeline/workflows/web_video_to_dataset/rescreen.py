import copy

import platform

import shutil


from common.storage.local import atomic_json, atomic_bytes, check_files, digest, locked, read_json, sha256

from drone_pipeline.tasks.annotation.task_annotate.semantic_gate import VERSION


from drone_pipeline.tasks.evaluation.multimodal_consistency import screen_rows

def rescreen(config, source_run_id, run_id=None, inspection_path=None):
    from drone_pipeline.workflows.web_video_to_dataset.workflow import Workflow, load_publication, publish
    source_folder, source_manifest, source_rows = load_publication(config["root"], source_run_id)
    check_files(source_folder, source_manifest["files"])
    source_digest = sha256(source_folder/"dataset_manifest.json")
    config = copy.deepcopy(config)
    config.update(gpu_enabled=False, execution_mode="derived_semantic_rescreen")
    config["namespace"] = source_manifest["namespace"]  # Same input dataset identity in Marquez.
    upstream = dict(run_id=source_run_id, dataset_version=source_manifest["dataset_version"],
        manifest_sha256=source_digest, namespace=source_manifest["namespace"],
        code_sha256=source_manifest["code_sha256"], stages=read_json(source_folder/"stage_history.json"))
    config["upstream"] = upstream
    config["parameters"] = config["parameters"] | {"semantic_gate_version": VERSION}
    inspection = read_json(inspection_path) if inspection_path else None
    if inspection:
        selected = next(r for r in source_rows if r["sample_id"] == inspection["sample_id"])
        if inspection["source_sha256"] != selected["source"]["sha256"] or inspection["reviewer_type"] != "ai_analysis":
            raise ValueError("inspection_provenance_invalid")
        config["inspection_sha256"] = digest(inspection)
    w = Workflow(config, run_id)
    if w.id == source_run_id:
        raise ValueError("cannot_mutate_source_run")
    with locked(w.run/"run.lock"):
        if (w.run/"identity.json").exists():
            old = read_json(w.run/"identity.json")
            if old["code_sha256"] != w.code_hash or old["config_sha256"] != w.config_hash:
                raise ValueError("changed_config_or_code_requires_new_run")
        if (w.run/"publication.json").exists():
            w.history = read_json(w.run/"stage_history.json")
            return w.finalize(read_json(w.run/"publication.json"), w.history[0]["output_dataset"])
        atomic_json(w.run/"config.json", config)
        atomic_json(w.run/"identity.json", dict(run_id=w.id, code_sha256=w.code_hash, config_sha256=w.config_hash))
        atomic_json(w.run/"code_manifest.json", w.code_files)
        atomic_bytes(w.run/"code_bundle.zip", w.code_zip)
        atomic_json(w.run/"environment.json", dict(python=platform.python_version(), hostname=platform.node(),
            execution_mode=config["execution_mode"], gpu_used=False, model_invocations_this_run=0))
        atomic_json(w.run/"upstream.json", upstream)
        # Copy bytes, not hard links: old and new immutable artifacts remain independent.
        shutil.copytree(source_folder/"artifacts", w.run/"artifacts", dirs_exist_ok=True)
        provenance = w.run/"artifacts/upstream_provenance"
        provenance.mkdir(parents=True, exist_ok=True)
        for name in ("dataset_manifest.json", "code_bundle.zip", "code_manifest.json", "parameters.json", "stage_history.json", "environment.json"):
            shutil.copyfile(source_folder/name, provenance/name)
        shutil.copyfile(source_folder/"duplicates.json", w.run/"duplicates.json")
        rows = copy.deepcopy(source_rows)
        for row in rows:
            row["processing_origin"] = upstream
            if inspection and row["sample_id"] == inspection["sample_id"]:
                row["inspection_note"] = inspection
                atomic_json(w.run/"artifacts/inspection_note.json", inspection)
        state = w.state("workflow", w.id, upstream["dataset_version"], parent=False)
        w.emit(state, "START")
        rows, node = w.stage("semantic_gate", upstream["dataset_version"],
            lambda: screen_rows(rows, w.run/"artifacts/semantic_gate"))
        atomic_json(w.run/"stage_history.json", w.history)
        atomic_json(w.run/"results.json", rows)
        if sha256(source_folder/"dataset_manifest.json") != source_digest:
            raise ValueError("upstream_changed_during_rescreen")
        publication = publish(w.root, w.id, rows, config, w.history, w.code_hash)
        return w.finalize(publication, node)


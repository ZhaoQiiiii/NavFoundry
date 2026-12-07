"""Configuration dispatcher over existing workflows, not a second pipeline engine.

The suite records actual child Runs. Unsupported semantic stages stay blocked;
review publications never imply training or TOS admission.
"""
from copy import deepcopy
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import uuid
import zipfile

from video2data.common.storage.local import atomic_json, atomic_bytes, digest, inventory, read_json, sha256, safe_child

WORKFLOWS = {"video_wm", "rgbd_geometry", "image_semantics", "mine_wyl"}
SUITE_JOB = "unified_small_poc.workflow"


def now():
    return datetime.now(timezone.utc).isoformat()


def load_config(path):
    path = Path(path).resolve()
    if path.suffix.lower() in {".yml", ".yaml"}:
        import yaml
        return yaml.safe_load(path.read_text())
    return read_json(path)


def safe_root(value):
    path = Path(value).expanduser().resolve()
    if path in {Path("/"), Path.home(), Path("/diff"), Path("/diff/workspace")} or len(path.parts) < 3:
        raise ValueError("unsafe_suite_root")
    return path


def stage_applicability(workflow, annotation=None):
    stages = {
        "acquisition": {"status": "available", "method": "existing_readonly_asset_episode_registration"},
        "processing_conversion": {"status": "available", "method": {
            "video_wm": "full_decode_and_small_model_proxy",
            "rgbd_geometry": "native_rgb_metric_depth_pose_import",
            "image_semantics": "native_image_geometry_and_qa_preview",
            "mine_wyl": "existing_wyl_virtual_camera_range_and_local_top_view"}[workflow]},
        "alignment": {"status": "not_applicable" if workflow == "image_semantics" else "limited",
            "method": {"video_wm": "source_pts_and_optional_source_sidecars_not_ego_action_sync",
                       "rgbd_geometry": "official_frame_pairing_not_new_sensor_calibration",
                       "image_semantics": "no_temporal_axis",
                       "mine_wyl": "cloud_odom_timestamp_gate_no_rgb_sync"}[workflow]},
        "segmentation": {"status": "not_applicable" if workflow == "image_semantics" else "limited",
            "method": "static_observation" if workflow == "image_semantics" else "model_window_or_sampled_frames_not_mission_action_segments"},
        "annotation": {"status": "source_import_only" if annotation else "blocked",
            "method": annotation or "no_semantic_operator_invoked"},
        "quality": {"status": "limited", "method": "readability_geometry_and_source_contract_checks_not_business_gold_set"},
        "freeze_export": {"status": "available", "method": "immutable_review_publication_and_real_lineage"},
        "training_feedback": {"status": "not_implemented", "reason": "no_training_or_deployment_run"},
        "tos_delivery": {"status": "not_implemented", "reason": "local_storage_only"},
    }
    if annotation == "auair":
        stages["alignment"] = {"status": "limited", "method": "official_image_state_timestamp_association_not_rgb_ros_sync"}
        stages["segmentation"] = {"status": "limited", "method": "ordered_source_observations_not_mission_or_action_boundaries"}
    return stages


def prepare_plan(config, base=None, only=None):
    if config.get("schema_version") != "unified-small-poc-1":
        raise ValueError("unsupported_suite_schema")
    root = safe_root(config["root"])
    from video2data.common.lineage.client import safe_endpoint
    endpoint = safe_endpoint(config["endpoint"])
    rows = config.get("branches", [])
    if not isinstance(rows, list) or not 1 <= len(rows) <= 8:
        raise ValueError("suite_requires_one_to_eight_explicit_branches")
    identifiers = [row.get("id") for row in rows]
    if any(not isinstance(x, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", x) for x in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("invalid_or_duplicate_branch_id")
    if only and not set(only).issubset(identifiers):
        raise ValueError("unknown_selected_branch")
    result = []
    for row in rows:
        if only and row["id"] not in only:
            continue
        workflow = row.get("workflow")
        if workflow not in WORKFLOWS:
            raise ValueError("unknown_suite_workflow")
        source_config = None
        if "config_path" in row:
            source_config = Path(row["config_path"])
            if not source_config.is_absolute():
                source_config = Path(base or ".") / source_config
            source_config = source_config.resolve()
            child = load_config(source_config)
        else:
            child = deepcopy(row.get("config", {}))
        child["root"] = str(root / "branches" / row["id"])
        child["endpoint"] = endpoint
        if workflow != "mine_wyl":
            if child.get("adapter") != workflow:
                raise ValueError("branch_adapter_mismatch")
            child["namespace"] = config.get("namespace", "wfzf_unified_small_20261016") + "." + row["id"]
            visual = [x for x in child.get("inputs", []) if x.get("role") in {"image", "video", "rgb"}]
            if not 1 <= len(visual) <= 16 or sum(x.get("role") == "video" for x in visual) > 2:
                raise ValueError("small_sample_limit_exceeded")
            paths = [Path(x["path"]).absolute() for x in child["inputs"]]
        else:
            if not 1 <= child.get("max_frames", 2) <= 2:
                raise ValueError("mine_suite_at_most_two_frames")
            paths = [Path(child["source"]).absolute()]
            if child.get("odom_source"):
                paths.append(Path(child["odom_source"]).absolute())
        for path in paths:
            if not path.is_file() or path.is_symlink() or path.resolve().is_relative_to(root):
                raise ValueError("missing_or_unsafe_suite_input")
        result.append({"id": row["id"], "workflow": workflow, "config": child,
            "source_config_path": str(source_config) if source_config else None,
            "source_config_sha256": sha256(source_config) if source_config else digest(child),
            "source_paths": [str(p) for p in paths], "source_bytes": sum(p.stat().st_size for p in paths),
            "stage_applicability": stage_applicability(workflow, child.get("annotation_source"))})
    return {"schema_version": "unified-small-poc-1", "root": str(root), "endpoint": endpoint,
        "namespace": config.get("namespace", "wfzf_unified_small_20261016"), "branches": result,
        "execution": "bounded_serial_cpu_existing_workflows", "downloads": False,
        "training_eligible": False, "split": "review_only"}


def _media_workflow(config, suite):
    from video2data.multisource.workflow import PublicMediaWorkflow

    class SuiteMediaWorkflow(PublicMediaWorkflow):
        def __init__(self, settings):
            super().__init__(settings)
            # The dispatch override itself affects parent provenance, so freeze
            # it alongside the existing exact source bundle.
            name = "video2data/unified.py"
            own = Path(__file__).read_bytes()
            with zipfile.ZipFile(io.BytesIO(self.code_zip)) as old:
                contents = {n: old.read(n) for n in old.namelist()}
            contents[name] = own
            payload = io.BytesIO()
            with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
                for member, data in sorted(contents.items()):
                    entry = zipfile.ZipInfo(member, (2020, 1, 1, 0, 0, 0)); entry.compress_type = zipfile.ZIP_DEFLATED
                    archive.writestr(entry, data)
            import hashlib
            self.code_files = [{"path": n, "sha256": hashlib.sha256(data).hexdigest()} for n, data in sorted(contents.items())]
            self.code_hash, self.code_zip = digest(self.code_files), payload.getvalue()

        def state_for(self, job, input_dataset, run_id=None, parent=None):
            state = super().state_for(job, input_dataset, run_id, parent)
            if parent is None:
                state["parent_run_id"] = suite["run_id"]
                state["parent_job"] = {"namespace": suite["namespace"], "name": SUITE_JOB}
            return state
    return SuiteMediaWorkflow(config)


def _run_branch(row, suite):
    c = row["config"]
    if row["workflow"] == "mine_wyl":
        from video2data.wyl_pipeline import run
        rid = run(c["root"], c["source"], c["endpoint"], serial=True, live=True,
            max_frames=c.get("max_frames", 2), start_cloud_index=c.get("start_cloud_index", 100),
            stride=c.get("stride", 10), batch_id=c.get("batch_id", "unified_mine_tiny"),
            odom_source_path=c.get("odom_source"), cloud_topic=c.get("cloud_topic", "/cloud_registered_no_point_filter"),
            odom_topic=c.get("odom_topic", "/ekf_quat/ekf_odom"))
        state = read_json(Path(c["root"]) / "runs" / rid / "state.json")
        return {"run_id": rid, "namespace": state["namespace"], "job_name": state["job_name"],
                "published_path": str(Path(c["root"]) / "published" / rid), "passed": state["lineage_status"] == "passed"}
    workflow = _media_workflow(c, suite)
    try:
        return workflow.run()
    except Exception as exc:
        exc.branch_run_id = workflow.run_id
        raise


def _contracts(published):
    result = {}
    for level in ("asset", "episode", "segment", "dataset"):
        path = published / (level + "_manifest.json")
        result[level] = {"status": "present" if path.is_file() else "not_provided",
            "path": str(path) if path.is_file() else None, "sha256": sha256(path) if path.is_file() else None}
    return result


def run_suite(plan, runner=None):
    from video2data.common.lineage.client import Outbox, make_event, validate_event, clean_error
    rid = str(uuid.uuid4()); work = Path(plan["root"]) / "runs" / rid
    work.mkdir(parents=True, exist_ok=False)
    atomic_json(work / "plan.json", plan)
    atomic_bytes(work / "dispatcher.py", Path(__file__).read_bytes())
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("dispatcher.py", "plan.json"):
            info = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0)); info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (work / name).read_bytes())
    atomic_bytes(work / "code_bundle.zip", bundle.getvalue())
    suite = {"run_id": rid, "namespace": plan["namespace"], "root": plan["root"]}
    state = {"run_id": rid, "namespace": plan["namespace"], "job_name": SUITE_JOB, "batch_id": "unified_small_poc",
        "input_dataset": "suite_configuration_" + digest(plan), "code_sha256": sha256(work / "dispatcher.py"),
        "parameters": {"plan_sha256": sha256(work / "plan.json")}, "schema_base_url": "http://127.0.0.1/unused",
        "stage": "dispatch", "processing_status": "running", "training_eligible": False,
        "source_code_location": {"type": "archive", "url": (work / "code_bundle.zip").as_uri()}}
    box = Outbox(work / "outbox", plan["endpoint"])
    box.enqueue(make_event(state, "START")); box.drain(attempts=1)
    branches = []
    for row in plan["branches"]:
        entry = {k: row[k] for k in ("id", "workflow", "stage_applicability", "source_config_sha256")}
        entry.update(root=row["config"]["root"], status="running", training_eligible=False)
        try:
            before = [{"path": p, "sha256": sha256(p), "size": Path(p).stat().st_size} for p in row["source_paths"]]
            result = (runner or _run_branch)(row, suite)
            for key in ("run_id", "namespace", "job_name", "published_path"):
                if key in result:
                    entry[key] = result[key]
            if not result.get("passed"):
                raise ValueError("branch_processing_or_lineage_not_verified")
            published = Path(result["published_path"])
            after = [{"path": p, "sha256": sha256(p), "size": Path(p).stat().st_size} for p in row["source_paths"]]
            if before != after:
                raise ValueError("source_changed_during_suite")
            manifest = published / "dataset_manifest.json"
            from video2data.common.lineage.client import query_run, query_dataset_version
            exact = query_run(plan["endpoint"], result["run_id"])
            frozen = read_json(manifest)
            expected_name = frozen.get("dataset_version", frozen.get("output_dataset"))
            versions = [v["datasetVersionId"] for v in exact.get("outputDatasetVersions", [])
                        if v["datasetVersionId"]["namespace"] == result["namespace"] and v["datasetVersionId"]["name"] == expected_name]
            if exact["id"] != result["run_id"] or exact["state"] != "COMPLETED" or len(versions) != 1:
                raise ValueError("child_exact_run_output_unverified")
            receiver = query_dataset_version(plan["endpoint"], versions[0])
            facet = receiver.get("facets", {}).get("drone_manifest", {})
            if facet.get("manifest_sha256") != sha256(manifest) or facet.get("manifest_uri") != manifest.as_uri():
                raise ValueError("child_output_manifest_not_queryable")
            if row["workflow"] != "mine_wyl":
                parent = exact.get("facets", {}).get("parent", {})
                if parent.get("run", {}).get("runId") != rid or parent.get("job", {}).get("namespace") != plan["namespace"] or parent.get("job", {}).get("name") != SUITE_JOB:
                    raise ValueError("child_suite_parent_unverified")
            entry.update(status="passed", run_id=result["run_id"], namespace=result["namespace"],
                job_name=result["job_name"], published_path=str(published), manifest_uri=manifest.as_uri(),
                manifest_sha256=sha256(manifest), contracts=_contracts(published), source_unchanged=True,
                source_audit=before, lineage={"standard_suite_parent": row["workflow"] != "mine_wyl",
                    "output_dataset_version": versions[0], "receiver_job_name": exact["jobVersion"]["name"],
                    "association": "standard_parent_run_facet" if row["workflow"] != "mine_wyl" else "suite_manifest_reference_only"})
        except Exception as exc:
            entry.update(status="failed", error=clean_error(exc), source_unchanged=None,
                         source_audit_status="unknown_not_rechecked_after_failure")
            if getattr(exc, "branch_run_id", None):
                entry["run_id"] = exc.branch_run_id
        branches.append(entry)
        atomic_json(work / "progress.json", {"run_id": rid, "branches": branches, "training_eligible": False})
    report = {"schema_version": "unified-small-poc-1", "run_id": rid, "namespace": plan["namespace"],
        "job_name": SUITE_JOB, "root": plan["root"], "endpoint": plan["endpoint"], "checked_at": now(),
        "branches": branches, "processing_passed": bool(branches) and all(x["status"] == "passed" for x in branches),
        "training_eligible": False, "split": "review_only", "tos_uploaded": False,
        "code_sha256": state["code_sha256"], "code_hash_basis": "dispatcher_python_bytes",
        "code_bundle_sha256": sha256(work / "code_bundle.zip"),
        "plan_sha256": sha256(work / "plan.json"),
        "acceptance_scope": "small_source_processing_and_provenance_not_training_or_business_semantic_acceptance"}
    manifest = work / "suite_manifest.json"
    atomic_json(manifest, report)
    state.update(stage="suite_report", processing_status="succeeded" if report["processing_passed"] else "failed",
        manifest_uri=manifest.as_uri(), manifest_sha256=sha256(manifest))
    event = make_event(state, "COMPLETE" if report["processing_passed"] else "FAIL", "suite_review_" + rid)
    # Actual child output datasets are inputs to the review summary. They retain
    # native namespaces; WYL references are not fabricated ParentRunFacets.
    for entry in branches:
        if entry["status"] == "passed":
            child_manifest = read_json(Path(entry["published_path"]) / "dataset_manifest.json")
            name = child_manifest.get("dataset_version", child_manifest.get("output_dataset"))
            event["inputs"].append({"namespace": entry["namespace"], "name": name, "facets": {}})
    validate_event(event); box.enqueue(event); delivery = box.drain(attempts=1)
    result = {**report, "manifest_uri": manifest.as_uri(), "manifest_sha256": sha256(manifest),
        "lineage_delivery": delivery, "passed": False, "verification_status": "pending"}
    atomic_json(work / "result.json", result)
    if report["processing_passed"] and delivery["pending"] == 0:
        try:
            verification = verify_suite(plan["root"], rid)
            result.update(passed=verification["passed"], verification_status="passed" if verification["passed"] else "failed",
                          verification=verification)
        except Exception as exc:
            result.update(verification_status="failed", verification_error=clean_error(exc))
        atomic_json(work / "result.json", result)
    atomic_json(Path(plan["root"]) / "suite_latest.json", result)
    return result


def verify_suite(root, run_id):
    from video2data.common.lineage.client import query_run, query_dataset_version
    work = safe_root(root) / "runs" / str(uuid.UUID(run_id))
    report = read_json(work / "result.json")
    manifest = work / "suite_manifest.json"
    if sha256(manifest) != report["manifest_sha256"]:
        raise ValueError("suite_manifest_changed")
    root_exact = query_run(report["endpoint"], report["run_id"])
    root_job = root_exact.get("jobVersion", {})
    if root_exact.get("id") != report["run_id"] or root_exact.get("state") != "COMPLETED" or root_job.get("namespace") != report["namespace"] or root_job.get("name") != SUITE_JOB:
        raise ValueError("suite_exact_identity_or_terminal_mismatch")
    execution = root_exact.get("facets", {}).get("drone_execution", {})
    if execution.get("manifest_uri") != manifest.as_uri() or execution.get("code_sha256") != sha256(work / "dispatcher.py") or execution.get("parameters_sha256") != digest({"plan_sha256": sha256(work / "plan.json")}):
        raise ValueError("suite_receiver_code_parameters_or_manifest_mismatch")
    outputs = [row["datasetVersionId"] for row in root_exact.get("outputDatasetVersions", [])
               if row["datasetVersionId"]["namespace"] == report["namespace"] and row["datasetVersionId"]["name"] == "suite_review_" + report["run_id"]]
    if len(outputs) != 1:
        raise ValueError("suite_receiver_output_missing")
    root_dataset = query_dataset_version(report["endpoint"], outputs[0])
    root_facet = root_dataset.get("facets", {}).get("drone_manifest", {})
    if root_facet.get("manifest_uri") != manifest.as_uri() or root_facet.get("manifest_sha256") != sha256(manifest) or root_facet.get("training_eligible") is not False:
        raise ValueError("suite_receiver_manifest_hash_mismatch")
    checked = []
    for branch in report["branches"]:
        if branch["status"] != "passed":
            checked.append({"id": branch["id"], "passed": False}); continue
        published = Path(branch["published_path"])
        if sha256(published / "dataset_manifest.json") != branch["manifest_sha256"]:
            raise ValueError("child_manifest_changed")
        for record in read_json(published / "dataset_manifest.json")["files"]:
            path = safe_child(published, record["path"])
            if path.stat().st_size != record["size"] or sha256(path) != record["sha256"]:
                raise ValueError("child_publication_changed")
        for source in branch["source_audit"]:
            if Path(source["path"]).stat().st_size != source["size"] or sha256(source["path"]) != source["sha256"]:
                raise ValueError("original_source_changed")
        exact = query_run(report["endpoint"], branch["run_id"])
        if exact["id"] != branch["run_id"] or exact["state"] != "COMPLETED" or exact.get("jobVersion", {}).get("namespace") != branch["namespace"]:
            raise ValueError("child_exact_run_unverified")
        if branch["lineage"]["standard_suite_parent"]:
            parent = exact.get("facets", {}).get("parent")
            if not parent or parent.get("run", {}).get("runId") != report["run_id"] or parent.get("job", {}).get("namespace") != report["namespace"] or parent.get("job", {}).get("name") != SUITE_JOB:
                raise ValueError("suite_standard_parent_mismatch")
        output_identity = branch["lineage"]["output_dataset_version"]
        if not any(row["datasetVersionId"] == output_identity for row in exact.get("outputDatasetVersions", [])):
            raise ValueError("child_receiver_output_version_mismatch")
        output = query_dataset_version(report["endpoint"], output_identity)
        output_facet = output.get("facets", {}).get("drone_manifest", {})
        if output_facet.get("manifest_sha256") != branch["manifest_sha256"] or output_facet.get("manifest_uri") != branch["manifest_uri"]:
            raise ValueError("child_receiver_manifest_mismatch")
        checked.append({"id": branch["id"], "passed": True, "run_id": branch["run_id"]})
    return {"passed": bool(checked) and all(x["passed"] for x in checked),
            "run_id": report["run_id"], "branches": checked, "training_eligible": False,
            "scope": "fresh_source_publication_hashes_and_exact_uuid_parent_queries"}

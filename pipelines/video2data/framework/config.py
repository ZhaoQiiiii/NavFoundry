"""Validated workflow profiles; deployment secrets stay outside frozen configuration."""
from pathlib import Path
import yaml

from video2data.common.contracts import reject_embedded_secrets
from video2data.common.storage.local import atomic_bytes, atomic_json, digest, read_json
from video2data.tasks.registry import REGISTRY, VIDEO_ORDER, validate_video_order

FAMILIES = {
    "video_to_review": "video2data.workflows.web_video_to_dataset",
    "generated_video_to_review": "video2data.workflows.generated_video_to_review",
    "mine_rosbag_to_review": "video2data.cli",
}
GENERATION_RUNTIME_FIELDS = (
    "root", "namespace", "lineage_endpoint", "vendor_cache", "source_csv",
    "source_csv_sha256", "curation_base_config", "cpu_python", "qwen",
    "minimax", "video")
GENERATION_MINIMAX_FIELDS = (
    "python", "port", "gpus", "model", "lora", "weights_manifest",
    "quality_debug_root")
ROS_RUNTIME_FIELDS = ("root", "source")


def load_profile(path):
    path = Path(path).resolve()
    profile = yaml.safe_load(path.read_text())
    reject_embedded_secrets(profile)
    if not isinstance(profile, dict) or profile.get("schema_version") != "workflow-profile-1":
        raise ValueError("workflow_profile_schema_invalid")
    if profile.get("workflow") not in FAMILIES:
        raise ValueError("workflow_not_registered")
    unknown = set(profile) - {"schema_version", "workflow", "runtime_config", "stages", "description"}
    if unknown:
        raise ValueError("unknown_workflow_profile_fields")
    if profile["workflow"] != "mine_rosbag_to_review":
        validate_video_order(profile.get("stages", VIDEO_ORDER))
    elif "stages" in profile:
        raise ValueError("ros_stage_order_managed_by_ros_workflow")
    config_path = (path.parent / profile["runtime_config"]).resolve()
    runtime = yaml.safe_load(config_path.read_text())
    reject_embedded_secrets(runtime)
    if not isinstance(runtime, dict):
        raise ValueError("runtime_config_must_be_mapping")
    return profile, config_path, runtime


def _require_fields(values, fields, name):
    if not isinstance(values, dict):
        raise ValueError(f"{name}_runtime_must_be_mapping")
    missing = [field for field in fields if field not in values]
    if missing:
        raise ValueError(f"missing_{name}_runtime_field: " + ", ".join(missing))


def _branch_profile(workflow, section):
    profile = {"schema_version": "workflow-profile-1", "workflow": workflow}
    if section.get("description"):
        profile["description"] = section["description"]
    if workflow != "mine_rosbag_to_review" and "stages" in section:
        profile["stages"] = list(section["stages"])
    return profile


def load_project_profile(path, workflow):
    """Extract one branch profile and its resolved runtime from a unified config.

    Branch-required fields are validated here, before any subprocess or frozen
    file is created; the original branch validators remain the final gate.
    """
    from video2data.configs.run_config import load_run_config
    from video2data.configs.sections import load_video_template

    if workflow not in FAMILIES:
        raise ValueError("workflow_not_registered")
    config = load_run_config(path)
    section = (config.get("workflows") or {}).get(workflow) or {}
    if not isinstance(section, dict):
        raise ValueError("workflow_section_must_be_mapping")
    if workflow == "video_to_review":
        runtime = load_video_template(path)
        profile = _branch_profile(workflow, section)
        validate_video_order(profile.get("stages", VIDEO_ORDER))
        return profile, runtime
    if workflow == "generated_video_to_review":
        runtime = section.get("runtime") or {}
        _require_fields(runtime, GENERATION_RUNTIME_FIELDS, "generated")
        _require_fields(runtime.get("minimax"), GENERATION_MINIMAX_FIELDS,
                        "generated_minimax")
        _require_fields(runtime.get("qwen"), ("endpoint", "model", "revision"),
                        "generated_qwen")
        profile = _branch_profile(workflow, section)
        validate_video_order(profile.get("stages", VIDEO_ORDER))
        return profile, runtime
    from video2data.config import Config

    runtime = section.get("runtime") or {}
    _require_fields(runtime, ROS_RUNTIME_FIELDS, "ros")
    if "stages" in section:
        raise ValueError("ros_stage_order_managed_by_ros_workflow")
    values = dict(runtime, root=Path(runtime["root"]),
                  source=Path(runtime["source"]))
    try:
        Config(**values).validate()
    except TypeError as error:
        raise ValueError(f"unknown_ros_runtime_field: {error}") from None
    return _branch_profile(workflow, section), runtime


def materialize_video_inputs(config_path, runtime):
    """Build the video branch inputs from run.video / run.input_dir before freezing."""
    from video2data.configs.run_config import load_run_config
    from video2data.tasks.acquisition.web_video_ingest.video_input import (
        collect_video_inputs,
        input_videos,
    )
    from video2data.workflows.web_video_to_dataset.workflow import (
        validate_config,
    )

    config = load_run_config(config_path)
    register = config.get("register") or {}
    if register.get("video"):
        videos = [Path(video) for video in register["video"]]
    elif register.get("input_dir"):
        videos = input_videos(Path(register["input_dir"]))
    else:
        raise ValueError("managed_profile_requires_video_input")
    materialized = collect_video_inputs(videos, runtime, Path(runtime["root"]))
    validate_config(materialized)
    return materialized


def frozen_runtime_path(runtime, workflow):
    root = Path(runtime["root"])
    ros = workflow == "mine_rosbag_to_review"
    return root / "framework_configs" / (
        workflow + (".yaml" if ros else ".json"))


def freeze_runtime(runtime, workflow):
    """Freeze a resolved branch runtime under its work root, without overwriting."""
    path = frozen_runtime_path(runtime, workflow)
    ros = workflow == "mine_rosbag_to_review"
    if path.exists():
        existing = (yaml.safe_load(path.read_text(encoding="utf-8"))
                    if ros else read_json(path))
        if existing != runtime:
            raise ValueError("framework_config_changed_use_new_root")
        return path
    if ros:
        atomic_bytes(path, yaml.safe_dump(runtime, sort_keys=False).encode("utf-8"))
    else:
        atomic_json(path, runtime)
    return path


def describe(profile, runtime):
    family = profile["workflow"]
    stages = VIDEO_ORDER if family != "mine_rosbag_to_review" else (
        "rosbag_ingest", "rosbag_prepare", "rosbag_to_bev", "rosbag_verify")
    return {
        "workflow": family, "runtime_sha256": digest(runtime),
        "purpose": "review", "training_eligible": False,
        "stages": [dict(REGISTRY.get(s).__dict__, execution="not_executed") for s in stages],
        "generation": "included_before_registration" if family == "generated_video_to_review" else "not_executed",
        "unavailable": [r for r in REGISTRY.describe() if r["availability"] != "implemented"],
        "note": "This is the execution plan, not a record of completed work.",
    }

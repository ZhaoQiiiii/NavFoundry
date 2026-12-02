"""Validated workflow profiles; deployment secrets stay outside frozen configuration."""
from pathlib import Path
import yaml

from common.contracts import reject_embedded_secrets
from common.storage.local import digest
from drone_pipeline.tasks.registry import REGISTRY, VIDEO_ORDER, validate_video_order

FAMILIES = {
    "video_to_review": "drone_pipeline.workflows.web_video_to_dataset",
    "generated_video_to_review": "drone_pipeline.workflows.generated_video_to_review",
    "mine_rosbag_to_review": "drone_pipeline.cli",
}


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

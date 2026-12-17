"""Validated workflow profiles; deployment secrets stay outside frozen configuration."""
from pathlib import Path
import yaml

from video2data.core.shared.contracts import reject_embedded_secrets
from video2data.core.shared.storage.local import atomic_json, digest, read_json
from video2data.core.stages.registry import REGISTRY, VIDEO_ORDER, validate_video_order

FAMILIES = {
    "video_to_review": "video2data.core",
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
    validate_video_order(profile.get("stages", VIDEO_ORDER))
    config_path = (path.parent / profile["runtime_config"]).resolve()
    runtime = yaml.safe_load(config_path.read_text())
    reject_embedded_secrets(runtime)
    if not isinstance(runtime, dict):
        raise ValueError("runtime_config_must_be_mapping")
    return profile, config_path, runtime


def _branch_profile(workflow, section):
    profile = {"schema_version": "workflow-profile-1", "workflow": workflow}
    if section.get("description"):
        profile["description"] = section["description"]
    if "stages" in section:
        profile["stages"] = list(section["stages"])
    return profile


def load_project_profile(path, workflow):
    """Extract one branch profile and its resolved runtime from a unified config.

    Branch-required fields are validated here, before any subprocess or frozen
    file is created; the original branch validators remain the final gate.
    """
    from video2data.core.profiles.run_config import load_run_config
    from video2data.core.profiles.sections import load_video_template

    if workflow not in FAMILIES:
        raise ValueError("workflow_not_registered")
    config = load_run_config(path)
    section = (config.get("workflows") or {}).get(workflow) or {}
    if not isinstance(section, dict):
        raise ValueError("workflow_section_must_be_mapping")
    runtime = load_video_template(path)
    profile = _branch_profile(workflow, section)
    validate_video_order(profile.get("stages", VIDEO_ORDER))
    return profile, runtime


def materialize_video_inputs(config_path, runtime):
    """Build the video branch inputs from run.video / run.input_dir before freezing."""
    from video2data.core.profiles.run_config import load_run_config
    from video2data.core.stages.register.input import (
        collect_video_inputs,
        input_videos,
    )
    from video2data.core.orch.workflow import (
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
    materialized = collect_video_inputs(
        videos, runtime, Path(runtime["root"]),
        source_kind=register.get("source_kind", "unknown"))
    validate_config(materialized)
    return materialized


def frozen_runtime_path(runtime, workflow):
    root = Path(runtime["root"])
    return root / "profile_configs" / (workflow + ".json")


def freeze_runtime(runtime, workflow):
    """Freeze a resolved branch runtime under its work root, without overwriting."""
    path = frozen_runtime_path(runtime, workflow)
    if path.exists():
        if read_json(path) != runtime:
            raise ValueError("profile_config_changed_use_new_root")
        return path
    atomic_json(path, runtime)
    return path


def describe(profile, runtime):
    family = profile["workflow"]
    return {
        "workflow": family, "runtime_sha256": digest(runtime),
        "purpose": "review", "training_eligible": False,
        "stages": [dict(REGISTRY.get(s).__dict__, execution="not_executed") for s in VIDEO_ORDER],
        "unavailable": [r for r in REGISTRY.describe() if r["availability"] != "implemented"],
        "note": "This is the execution plan, not a record of completed work.",
    }

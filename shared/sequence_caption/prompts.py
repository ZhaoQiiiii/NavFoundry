"""Prompt templates for the structured VLM caption backend."""

import json

from .schema import SEMANTIC_TAG_VALUES

VLM_PROMPT_VERSION = "v1"

SEMANTIC_RESPONSE_KEYS = (
    "camera_motion",
    "scene_summary",
    "motion_trends",
    "scene_keywords",
    "shot_summary",
    "tags",
)

SOURCE_METADATA_KEYS = (
    "coordinate_domain",
    "pose_subject",
    "subject_axes",
    "reference_axes",
    "scale_status",
    "ground_truth_fields",
    "state_sources",
)

SYSTEM_PROMPT = (
    "You are a video captioning assistant for robot navigation datasets. "
    "Return only one valid JSON object with no markdown fences or extra text."
)


def format_allowed_tags():
    return "\n".join(
        "- %s: %s" % (key, ", ".join(values))
        for key, values in SEMANTIC_TAG_VALUES.items())


def build_user_prompt(caption_payload, meta):
    """Build the textual user prompt with motion and source metadata context."""
    motion_summary = caption_payload.get("motion", {}).get("summary", "")
    metadata = {}
    if isinstance(meta, dict):
        for key in SOURCE_METADATA_KEYS:
            if key in meta:
                metadata[key] = meta[key]
    metadata_text = json.dumps(
        metadata, ensure_ascii=False, sort_keys=True)
    keys_text = ", ".join(SEMANTIC_RESPONSE_KEYS)
    return (
        "Describe the observed camera sequence using the provided frames.\n"
        "Trajectory motion summary: %s\n"
        "Source metadata from meta.json: %s\n"
        "Return only the JSON object; do not wrap it in markdown fences.\n"
        "Return exactly one JSON object with these keys: %s.\n"
        "camera_motion, scene_summary, shot_summary must be strings. "
        "motion_trends and scene_keywords must be lists of strings. "
        "tags must be an object with exactly scene_type, lighting, "
        "time_of_day, weather, crowd_density.\n"
        "Allowed tag values:\n%s"
        % (motion_summary, metadata_text, keys_text,
           format_allowed_tags())
    )

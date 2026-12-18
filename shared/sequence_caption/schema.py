"""Caption sidecar schema, validation and atomic JSON IO."""

import json
import os
from pathlib import Path

CAPTION_FILENAME = "caption.json"
CAPTION_SCHEMA = "nav-foundry/sequence-caption-v1"

MOTION_VOCABULARY = (
    "forward", "backward", "left", "right", "up", "down",
    "yaw_left", "yaw_right", "pitch_up", "pitch_down",
    "roll_ccw", "roll_cw", "stay",
)

SEMANTIC_TAG_VALUES = {
    "scene_type": ("Interior", "Exterior", "Mixed", "Unknown"),
    "lighting": ("Bright", "Dim", "Dark", "Mixed", "Unknown"),
    "time_of_day": ("Daytime", "Night", "Dusk/Dawn", "Indoor", "Unknown"),
    "weather": ("Clear", "Rainy", "Snowy", "Foggy", "Overcast", "Unknown"),
    "crowd_density": ("Empty", "Sparse", "Moderate", "Crowded", "Unknown"),
}

CAPTION_TYPES = ("trajectory_motion_with_semantic",)
REVIEW_STATUSES = ("unreviewed", "keep", "reject")

CAPTION_TOP_LEVEL_KEYS = {
    "schema", "sequence_id", "generated_at", "caption_type",
    "motion", "semantic", "review_status",
}
MOTION_KEYS = {"vocabulary", "instructions", "summary", "parameters", "generator"}
MOTION_PARAMETER_KEYS = {
    "intervals", "alphas", "translation_scale",
    "min_translation_threshold", "rotation_threshold_deg",
    "max_instructions",
}
MOTION_GENERATOR_KEYS = {"name", "version"}
SEGMENT_KEYS = {
    "start_frame", "end_frame", "start_time", "end_time", "instructions",
}
SEMANTIC_KEYS = {
    "camera_motion", "scene_summary", "motion_trends", "scene_keywords",
    "shot_summary", "tags", "generator",
}
SEMANTIC_GENERATOR_KEYS = {"name", "model", "prompt_version", "frame_count"}


def reject_caption_json_constant(value):
    raise ValueError("non-finite JSON constant %s" % value)


def is_nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value):
    return (not isinstance(value, bool)
            and isinstance(value, (int, float))
            and value == value
            and value not in (float("inf"), float("-inf")))


def check_exact_keys(payload, expected, path, errors):
    if not isinstance(payload, dict):
        errors.append("%s must be an object" % path)
        return False
    missing = sorted(expected - set(payload))
    extra = sorted(set(payload) - expected)
    if missing:
        errors.append("%s is missing keys: %s" % (path, ", ".join(missing)))
    if extra:
        errors.append("%s has unexpected keys: %s" % (path, ", ".join(extra)))
    return not missing and not extra


def validate_motion(motion, errors):
    if not check_exact_keys(motion, MOTION_KEYS, "motion", errors):
        if not isinstance(motion, dict):
            return
    if motion.get("vocabulary") != list(MOTION_VOCABULARY):
        errors.append(
            "motion.vocabulary must be the exact motion vocabulary")
    instructions = motion.get("instructions")
    if not isinstance(instructions, list) or not instructions:
        errors.append("motion.instructions must be a non-empty list")
    else:
        previous_end = None
        for index, segment in enumerate(instructions):
            path = "motion.instructions[%d]" % index
            if not check_exact_keys(segment, SEGMENT_KEYS, path, errors):
                if not isinstance(segment, dict):
                    continue
            start = segment.get("start_frame")
            end = segment.get("end_frame")
            if not is_integer(start) or start < 0:
                errors.append(
                    "%s.start_frame must be a non-negative integer" % path)
            if not is_integer(end) or end < 0:
                errors.append(
                    "%s.end_frame must be a non-negative integer" % path)
            if is_integer(start) and is_integer(end):
                if start >= end:
                    errors.append(
                        "%s.end_frame must be greater than start_frame" % path)
                if previous_end is not None and start < previous_end:
                    errors.append(
                        "%s must be ordered and non-overlapping" % path)
                previous_end = end
            start_time = segment.get("start_time")
            end_time = segment.get("end_time")
            if not is_finite_number(start_time):
                errors.append(
                    "%s.start_time must be a finite number" % path)
            if not is_finite_number(end_time):
                errors.append(
                    "%s.end_time must be a finite number" % path)
            if (is_finite_number(start_time) and is_finite_number(end_time)
                    and start_time > end_time):
                errors.append(
                    "%s.start_time must not exceed end_time" % path)
            labels = segment.get("instructions")
            if not isinstance(labels, list) or not labels:
                errors.append(
                    "%s.instructions must be a non-empty list" % path)
            else:
                for label in labels:
                    if not isinstance(label, str) \
                            or label not in MOTION_VOCABULARY:
                        errors.append(
                            "%s.instructions contains invalid instruction %r"
                            % (path, label))
    if not isinstance(motion.get("summary"), str):
        errors.append("motion.summary must be a string")
    parameters = motion.get("parameters")
    if check_exact_keys(parameters, MOTION_PARAMETER_KEYS,
                        "motion.parameters", errors):
        intervals = parameters.get("intervals")
        if not isinstance(intervals, list) or not intervals \
                or any(not is_integer(value) or value <= 0
                       for value in intervals):
            errors.append(
                "motion.parameters.intervals must be positive integers")
        alphas = parameters.get("alphas")
        if not isinstance(alphas, list) or not alphas \
                or any(not is_finite_number(value) or value <= 0
                       for value in alphas):
            errors.append(
                "motion.parameters.alphas must be positive numbers")
        for key in ("translation_scale", "min_translation_threshold",
                    "rotation_threshold_deg"):
            value = parameters.get(key)
            if not is_finite_number(value) or value < 0:
                errors.append(
                    "motion.parameters.%s must be a non-negative number" % key)
        max_instructions = parameters.get("max_instructions")
        if not is_integer(max_instructions) or max_instructions <= 0:
            errors.append(
                "motion.parameters.max_instructions must be a positive integer")
    generator = motion.get("generator")
    if check_exact_keys(generator, MOTION_GENERATOR_KEYS,
                        "motion.generator", errors):
        for key in sorted(MOTION_GENERATOR_KEYS):
            if not is_nonempty_string(generator.get(key)):
                errors.append(
                    "motion.generator.%s must be a non-empty string" % key)


def validate_semantic(semantic, errors):
    if not check_exact_keys(semantic, SEMANTIC_KEYS, "semantic", errors):
        if not isinstance(semantic, dict):
            return
    for key in ("camera_motion", "scene_summary", "shot_summary"):
        if not is_nonempty_string(semantic.get(key)):
            errors.append(
                "semantic.%s must be a non-empty string" % key)
    for key in ("motion_trends", "scene_keywords"):
        value = semantic.get(key)
        if not isinstance(value, list) \
                or any(not is_nonempty_string(item) for item in value):
            errors.append(
                "semantic.%s must be a list of non-empty strings" % key)
    tags = semantic.get("tags")
    if check_exact_keys(tags, set(SEMANTIC_TAG_VALUES),
                        "semantic.tags", errors):
        for key, allowed in SEMANTIC_TAG_VALUES.items():
            value = tags.get(key)
            if value not in allowed:
                errors.append(
                    "semantic.tags.%s must be one of %s"
                    % (key, ", ".join(allowed)))
    generator = semantic.get("generator")
    if check_exact_keys(generator, SEMANTIC_GENERATOR_KEYS,
                        "semantic.generator", errors):
        for key in ("name", "model", "prompt_version"):
            if not is_nonempty_string(generator.get(key)):
                errors.append(
                    "semantic.generator.%s must be a non-empty string" % key)
        frame_count = generator.get("frame_count")
        if not is_integer(frame_count) or frame_count <= 0:
            errors.append(
                "semantic.generator.frame_count must be a positive integer")


def expected_sequence_id(sequence_dir):
    record_path = Path(sequence_dir) / "record.json"
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    sequence_id = record.get("sequence_id")
    return sequence_id if isinstance(sequence_id, str) else None


def validate_caption(payload, *, sequence_dir=None):
    """Validate a caption payload; return passed/errors without raising."""
    errors = []
    if not isinstance(payload, dict):
        return {"passed": False, "errors": ["caption must be an object"]}
    if not check_exact_keys(payload, CAPTION_TOP_LEVEL_KEYS,
                            "caption", errors):
        pass
    if payload.get("schema") != CAPTION_SCHEMA:
        errors.append(
            "caption.schema must be %r" % CAPTION_SCHEMA)
    sequence_id = payload.get("sequence_id")
    if not is_nonempty_string(sequence_id):
        errors.append("sequence_id must be a non-empty string")
    elif sequence_dir is not None:
        expected = expected_sequence_id(sequence_dir)
        if expected is not None and sequence_id != expected:
            errors.append(
                "sequence_id does not match record.json sequence_id")
    if not is_nonempty_string(payload.get("generated_at")):
        errors.append("caption.generated_at must be a non-empty string")
    caption_type = payload.get("caption_type")
    if caption_type not in CAPTION_TYPES:
        errors.append(
            "caption.caption_type must be %s" % CAPTION_TYPES[0])
    semantic = payload.get("semantic")
    if semantic is None:
        errors.append("caption.semantic must be an object")
    else:
        validate_semantic(semantic, errors)
    if payload.get("review_status") not in REVIEW_STATUSES:
        errors.append(
            "caption.review_status must be one of %s"
            % ", ".join(REVIEW_STATUSES))
    motion = payload.get("motion")
    if motion is None:
        errors.append("motion must be an object")
    else:
        validate_motion(motion, errors)
    return {"passed": not errors, "errors": errors}


def load_caption(sequence_dir):
    """Return the caption JSON object for a sequence, or None when absent."""
    path = Path(sequence_dir) / CAPTION_FILENAME
    if not path.exists():
        return None
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=reject_caption_json_constant)
    except (OSError, ValueError) as exc:
        raise ValueError("invalid caption.json: %s" % exc) from exc
    if not isinstance(payload, dict):
        raise ValueError("invalid caption.json: must be an object")
    return payload


def write_caption(sequence_dir, payload):
    """Atomically write caption.json inside a sequence directory."""
    directory = Path(sequence_dir)
    path = directory / CAPTION_FILENAME
    temp_path = directory / (CAPTION_FILENAME + ".tmp")
    text = json.dumps(
        payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    try:
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, path)
    except BaseException:
        if temp_path.exists():
            temp_path.unlink()
        raise
    return path

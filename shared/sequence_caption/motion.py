"""Deterministic trajectory-to-motion caption generation."""

from collections import Counter
from datetime import datetime, timezone

import numpy as np

from shared.sequence_reader import load_sequence, subject_basis
from shared.sequence_reader.normalize import (
    quat_conjugate,
    quat_multiply,
    quat_normalize,
    rotation_from_quaternion,
)

from .schema import CAPTION_SCHEMA, MOTION_VOCABULARY

DEFAULT_MOTION_OPTIONS = {
    "intervals": [1, 3, 5],
    "alphas": [0.03, 0.05, 0.1],
    "translation_scale": 1.1,
    "min_translation_threshold": 0.01,
    "rotation_threshold_deg": 1.5,
    "max_instructions": 4,
}

MOTION_GENERATOR = {
    "name": "trajectory-motion-template",
    "version": "1",
}

CONFLICT_OPPOSITES = {
    "forward": "backward",
    "backward": "forward",
    "left": "right",
    "right": "left",
    "up": "down",
    "down": "up",
    "yaw_left": "yaw_right",
    "yaw_right": "yaw_left",
    "pitch_up": "pitch_down",
    "pitch_down": "pitch_up",
    "roll_ccw": "roll_cw",
    "roll_cw": "roll_ccw",
}


def navigation_matrix_from_basis(basis):
    """Build navigation rows [forward, left, up] from a subject basis."""
    forward = np.asarray(basis["forward"], dtype=np.float64)
    right = np.asarray(basis["right"], dtype=np.float64)
    up = np.asarray(basis["up"], dtype=np.float64)
    return np.vstack([forward, -right, up])


def subject_to_navigation_matrix(subject_axes):
    """Return the 3x3 matrix mapping subject axes to [forward, left, up]."""
    basis = subject_basis("body", subject_axes)
    return navigation_matrix_from_basis(basis)


def smooth_poses(positions, quaternions, alpha):
    """EMA-smooth positions and hemisphere-aligned quaternions.

    ``alpha`` is the weight kept from the previous filtered pose, so larger
    values smooth more; ``alpha=0`` returns the raw trajectory.
    """
    positions = np.asarray(positions, dtype=np.float64)
    quaternions = np.asarray(quaternions, dtype=np.float64)
    prior_weight = float(alpha)
    current_weight = 1.0 - prior_weight
    smoothed_p = np.empty_like(positions)
    smoothed_q = np.empty_like(quaternions)
    smoothed_p[0] = positions[0]
    smoothed_q[0] = quat_normalize(quaternions[0])
    for index in range(1, len(positions)):
        smoothed_p[index] = (
            current_weight * positions[index]
            + prior_weight * smoothed_p[index - 1])
        current_q = quaternions[index]
        last_q = smoothed_q[index - 1]
        if float(np.dot(last_q, current_q)) < 0.0:
            current_q = -current_q
        blended = current_weight * current_q + prior_weight * last_q
        smoothed_q[index] = quat_normalize(blended)
    return smoothed_p, smoothed_q


def dynamic_translation_threshold(positions, translation_scale,
                                  min_translation_threshold):
    count = len(positions)
    if count <= 1:
        return float(min_translation_threshold)
    total_distance = float(
        np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
    scaled = total_distance / count / float(translation_scale)
    return max(scaled, float(min_translation_threshold))


def pair_instructions(start, end, positions, quaternions, matrix,
                      translation_threshold, rotation_threshold_rad):
    """Classify one pose pair into vocabulary instructions."""
    rotation_start = rotation_from_quaternion(quaternions[start])
    nav_delta = matrix @ rotation_start.T @ (
        positions[end] - positions[start])
    q_delta = quat_multiply(
        quat_conjugate(quaternions[start]), quaternions[end])
    rotation_nav = matrix @ rotation_from_quaternion(q_delta) @ matrix.T

    instructions = []
    if nav_delta[0] > translation_threshold:
        instructions.append("forward")
    elif nav_delta[0] < -translation_threshold:
        instructions.append("backward")
    if nav_delta[1] > translation_threshold:
        instructions.append("left")
    elif nav_delta[1] < -translation_threshold:
        instructions.append("right")
    if nav_delta[2] > translation_threshold:
        instructions.append("up")
    elif nav_delta[2] < -translation_threshold:
        instructions.append("down")

    yaw = float(np.arctan2(rotation_nav[1, 0], rotation_nav[0, 0]))
    pitch = float(np.arcsin(np.clip(rotation_nav[2, 0], -1.0, 1.0)))
    roll = float(np.arctan2(rotation_nav[2, 1], rotation_nav[1, 1]))
    if yaw > rotation_threshold_rad:
        instructions.append("yaw_left")
    elif yaw < -rotation_threshold_rad:
        instructions.append("yaw_right")
    if pitch > rotation_threshold_rad:
        instructions.append("pitch_up")
    elif pitch < -rotation_threshold_rad:
        instructions.append("pitch_down")
    if roll > rotation_threshold_rad:
        instructions.append("roll_ccw")
    elif roll < -rotation_threshold_rad:
        instructions.append("roll_cw")
    return instructions if instructions else ["stay"]


def remove_conflicting_instructions(ranked_votes):
    selected = []
    selected_labels = set()
    for label, count in ranked_votes:
        opposite = CONFLICT_OPPOSITES.get(label)
        if opposite in selected_labels:
            continue
        selected.append((label, count))
        selected_labels.add(label)
    return selected


def select_instructions(votes, max_instructions):
    vocabulary_order = {
        label: index for index, label in enumerate(MOTION_VOCABULARY)}
    ranked = sorted(
        votes.items(),
        key=lambda item: (-item[1], vocabulary_order.get(item[0], 999)))
    selected = remove_conflicting_instructions(ranked)
    non_stay = [(label, count) for label, count in selected
                if label != "stay"]
    if not non_stay:
        return ["stay"]
    if len(non_stay) == 1:
        chosen = [non_stay[0][0]]
    else:
        max_vote = non_stay[0][1]
        second_vote = non_stay[1][1]
        if max_vote >= second_vote * 3:
            chosen = [label for label, count in non_stay
                      if count == max_vote]
        else:
            cutoff = max_vote * 0.5
            chosen = [label for label, count in non_stay
                      if count >= cutoff][:int(max_instructions)]
    chosen = sorted(
        dict.fromkeys(chosen),
        key=lambda label: vocabulary_order.get(label, 999))
    return chosen if chosen else ["stay"]


def combine_parameter_votes(parameter_results, frame_count, max_instructions):
    combined = []
    for frame in range(frame_count):
        votes = Counter()
        for result in parameter_results:
            for label in result[frame]:
                votes[label] += 1
        combined.append(select_instructions(votes, max_instructions))
    return combined


def merge_segments(frame_instructions, timestamps):
    origin = float(timestamps[0]) if len(timestamps) else 0.0
    segments = []
    for frame, labels in enumerate(frame_instructions):
        if segments and segments[-1]["instructions"] == labels:
            segments[-1]["end_frame"] = frame + 1
        else:
            segments.append({
                "start_frame": frame,
                "end_frame": frame + 1,
                "instructions": list(labels),
            })
    return [{
        "start_frame": segment["start_frame"],
        "end_frame": segment["end_frame"],
        "start_time": round(
            float(timestamps[segment["start_frame"]]) - origin, 3),
        "end_time": round(
            float(timestamps[segment["end_frame"] - 1]) - origin, 3),
        "instructions": segment["instructions"],
    } for segment in segments]


def format_summary(segments):
    return "; ".join(
        "%.3f-%.3fs: %s"
        % (segment["start_time"], segment["end_time"],
           ", ".join(segment["instructions"]))
        for segment in segments)


def resolve_options(options):
    merged = dict(DEFAULT_MOTION_OPTIONS)
    if options:
        merged.update(options)
    return {
        "intervals": [int(value) for value in merged["intervals"]],
        "alphas": [float(value) for value in merged["alphas"]],
        "translation_scale": float(merged["translation_scale"]),
        "min_translation_threshold": float(
            merged["min_translation_threshold"]),
        "rotation_threshold_deg": float(merged["rotation_threshold_deg"]),
        "max_instructions": int(merged["max_instructions"]),
    }


def generate_motion_caption(sequence_dir, *, options=None):
    """Generate the deterministic motion portion of a caption payload."""
    sequence = load_sequence(sequence_dir)
    meta = sequence["meta"]
    basis = subject_basis(meta.get("pose_subject"), meta.get("subject_axes"))
    matrix = navigation_matrix_from_basis(basis)
    parameters = resolve_options(options)
    positions = np.asarray(sequence["trajectory"]["p"], dtype=np.float64)
    quaternions = np.asarray(sequence["trajectory"]["q"], dtype=np.float64)
    timestamps = np.asarray(sequence["timestamps"], dtype=np.float64)
    frame_count = len(positions)
    parameter_results = []
    for interval in parameters["intervals"]:
        for alpha in parameters["alphas"]:
            smoothed_p, smoothed_q = smooth_poses(
                positions, quaternions, alpha)
            translation_threshold = dynamic_translation_threshold(
                positions, parameters["translation_scale"],
                parameters["min_translation_threshold"])
            rotation_threshold_rad = (
                np.deg2rad(parameters["rotation_threshold_deg"])
                * np.sqrt(interval) / 1.8)
            frame_results = []
            for frame in range(frame_count):
                if frame + interval < frame_count:
                    start, end = frame, frame + interval
                elif frame - interval >= 0:
                    start, end = frame - interval, frame
                else:
                    frame_results.append(["stay"])
                    continue
                frame_results.append(pair_instructions(
                    start, end, smoothed_p, smoothed_q, matrix,
                    translation_threshold, rotation_threshold_rad))
            parameter_results.append(frame_results)
    frame_instructions = combine_parameter_votes(
        parameter_results, frame_count, parameters["max_instructions"])
    segments = merge_segments(frame_instructions, timestamps)
    return {
        "schema": CAPTION_SCHEMA,
        "sequence_id": sequence["sequence_id"],
        "generated_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "caption_type": "trajectory_motion",
        "motion": {
            "vocabulary": list(MOTION_VOCABULARY),
            "instructions": segments,
            "summary": format_summary(segments),
            "parameters": parameters,
            "generator": dict(MOTION_GENERATOR),
        },
        "semantic": None,
    }

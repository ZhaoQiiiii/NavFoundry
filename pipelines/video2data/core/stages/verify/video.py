"""独立验收：从当前 Run 的原始产物重新取证。

不能照抄 workflow 的 succeeded 标记；结构验收通过不代表语义正确，也不代表
人工复核或训练准入。旧发布包验收已随旧九阶段链路退出。
"""
from pathlib import Path

from video2data.core.shared.contracts import vipe_units
from video2data.core.shared.contracts.scene_refinement import (
    SCENE_REFINEMENT_VERSION,
    effective_quality,
)
from video2data.core.shared.contracts.video_stages import VIDEO_ORDER


def validate_quality_refinement(row):
    """Recompute scene-aware quality and reject a tampered refinement or verdict.

    Only the current rule version is re-derivable. A stored other version is a
    legacy frozen record: this verifier cannot reproduce its rule set, so it
    does not compare it against current rules.
    """
    analysis = row.get("analysis") or {}
    refinement = analysis.get("quality_refinement")
    if refinement is None:
        return
    if refinement.get("version") != SCENE_REFINEMENT_VERSION:
        return
    effective = effective_quality(row.get("quality") or {}, analysis)
    if refinement != effective.get("quality_refinement"):
        raise ValueError("quality_refinement_mismatch")
    info = row.get("quality_info")
    if isinstance(info, dict):
        if info.get("status") != effective.get("status"):
            raise ValueError("quality_refinement_mismatch")
        if info.get("anomalies") != effective.get("anomalies"):
            raise ValueError("quality_refinement_mismatch")


def sequence_run_verification(run, rows, config):
    """Verify a sequence run from its raw artifacts, never from stored status flags."""
    run = Path(run)
    errors = []
    readable = [row for row in rows
                if (row.get("quality") or {}).get("readable")]
    cpu_passed = all(
        (row.get("register") or {}).get("execution") == "succeeded"
        and (row.get("quality") or {}).get("execution") == "succeeded"
        for row in rows)
    blocked, failed = [], []
    for name in VIDEO_ORDER:
        executions = [row.get(name) for row in rows
                      if isinstance(row.get(name), dict)]
        if any(value.get("execution") == "blocked" for value in executions):
            blocked.append(name)
        if any(value.get("execution") == "failed" for value in executions):
            failed.append(name)
    for row in rows:
        try:
            validate_quality_refinement(row)
        except (TypeError, ValueError) as error:
            errors.append("quality_refinement: " + str(error))
    try:
        model = independent_vipe_check(run, rows)
    except (AttributeError, KeyError, OSError, StopIteration,
            TypeError, ValueError) as error:
        model = {"passed": False, "errors": [str(error)],
                 "vipe_expected": 0, "vipe_attempted": 0, "vipe_valid": 0,
                 "scope": "runtime_and_structure_not_semantic_accuracy"}
    errors.extend(model.get("errors") or [])
    expected = model.get("vipe_expected", 0)
    complete = (
        expected > 0
        and model.get("vipe_attempted") == expected
        and model.get("vipe_valid") == expected)
    model["passed"] = bool(model.get("passed")) and complete
    if not readable:
        errors.append("no_readable_video")
    if expected == 0:
        errors.append("model_evidence_missing")
    passed = bool(cpu_passed and not blocked and not failed
                  and model.get("passed") and not errors)
    return {
        "cpu_processing_passed": bool(cpu_passed),
        "blocked_stages": blocked,
        "failed_stages": failed,
        "model_verification": model,
        "errors": errors,
        "passed": passed,
        "processing_complete": passed,
    }


def independent_vipe_check(folder, rows):
    """Re-read ViPE pose artifacts for the managed sequence chain.

    The adapter's ``model_called`` flag is not evidence by itself: every
    expected analysis unit needs a matching invocation, a readable pose and
    intrinsics pair, and a source-frame mapping that agrees with the receipt.
    """
    import numpy as np
    vipe_expected = vipe_attempted = vipe_valid = 0
    errors = []
    for row in rows:
        if not (row.get("quality") or {}).get("readable"):
            continue
        units = vipe_units.units(row.get("analysis", row.get("segments")))
        vipe_expected += len(units)
        for shot in (row.get("vipe") or {}).get("shots", []):
            base = folder / row["vipe"]["artifact_dir"] / vipe_units.unit_id(shot)
            if (base / "invocation.json").exists() and shot.get("model_called"):
                vipe_attempted += 1
            if shot.get("execution") != "succeeded":
                continue
            try:
                unit = next(item for item in units
                            if vipe_units.unit_id(item) == vipe_units.unit_id(shot))
                stem = (shot["output_stem"] if "output_stem" in shot
                        else Path(unit["media"]).stem)
                pose = np.load(base / "pose" / (stem + ".npz"),
                               allow_pickle=False)
                intr = np.load(base / "intrinsics" / (stem + ".npz"),
                               allow_pickle=False)
                if not np.array_equal(pose["inds"], intr["inds"]):
                    raise ValueError("independent_pose_index_mismatch")
                vipe_units.validate_pose(
                    pose["data"], intr["data"], pose["inds"],
                    unit["end_frame_exclusive"] - unit["start_frame"])
                if [item["source_frame_index"] for item in shot["rows"]] != (
                        pose["inds"] + unit["start_frame"]).tolist():
                    raise ValueError(
                        "independent_pose_source_mapping_mismatch")
                vipe_valid += 1
            except (KeyError, OSError, StopIteration, TypeError,
                    ValueError) as error:
                errors.append(f"{row.get('sample_id')}: {error}")
    passed = (vipe_expected > 0 and vipe_attempted == vipe_expected
              and vipe_valid == vipe_expected)
    return dict(vipe_expected=vipe_expected, vipe_attempted=vipe_attempted,
                vipe_valid=vipe_valid, passed=passed, errors=errors,
                scope="runtime_and_structure_not_semantic_accuracy")

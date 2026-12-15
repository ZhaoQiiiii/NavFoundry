"""按用途判定的训练准入：视频预训练、WAM、VLA 原生/米制目标与控制。

父包 keep 只表示父样本通过既有复核，不能替代新目标/指令的派生审核。派生审核
必须绑定当前候选摘要；候选摘要由父 manifest、源码/冻结配置、几何、窗口、任务、
目标和指令内容共同决定。尺度与外参证据只在其声明的坐标域内有效。缺少描述不
影响无文本用途；原生尺度目标与米制 planner profile 严格隔离；飞控动作始终不支持。
"""
import math

import numpy as np

from video2data.common.storage.local import digest

SCHEMA_VERSION = "training-eligibility-v1"
PROFILES = ("video_pretrain", "wam_camera_motion_native_v1",
            "vla_goal3d_native_v1", "vla_goal3d_metric_v1", "vla_control")


def _domain_identity(domain):
    return {key: domain.get(key) for key in (
        "coordinate_frame_id", "window_id", "status", "origin", "backend",
        "scale_status", "scale_domain_id", "metric_ground_truth", "rows", "missing")}


def _task_identity(task):
    goal = task.get("goal") or {}
    instruction = task.get("instruction") or {}
    return {"task_id": task.get("task_id"), "sample_id": task.get("sample_id"),
            "coordinate_frame_id": task.get("coordinate_frame_id"),
            "task_start_frame": task.get("task_start_frame"),
            "task_end_frame": task.get("task_end_frame"),
            "goal": {key: goal.get(key) for key in (
                "valid", "goal_frame_index", "goal_camera", "goal_meters", "goal_body",
                "units", "metric_ready", "goal_origin", "scale_domain_id")},
            "instruction": {key: instruction.get(key) for key in ("instruction", "instruction_origin")}}


def candidate_identity(sample, geometry, windows, tasks, policy):
    policy = policy or {}
    parent = sample.get("parent_manifest_sha256") or policy.get("parent_manifest_sha256")
    source = (sample.get("source") or {}).get("sha256")
    code = policy.get("code_manifest_sha256") or policy.get("code_sha256")
    config = policy.get("config_sha256") or policy.get("policy_sha256")
    components = {
        "parent_manifest_sha256": parent,
        "source_sha256": source,
        "code_manifest_sha256": code,
        "config_sha256": config,
        "geometry": [digest(_domain_identity(domain))
                     for domain in (geometry or {}).get("domains", [])],
        "windows": [digest(window) for window in windows or []],
        "tasks": [digest(_task_identity(task)) for task in tasks or []],
    }
    missing = []
    if not parent:
        missing.append("parent_manifest_digest_missing")
    if not source:
        missing.append("source_sha256_missing")
    if not code:
        missing.append("code_manifest_digest_missing")
    if not config:
        missing.append("config_digest_missing")
    return {"candidate_digest": digest(components), "components": components, "missing": missing}


def _base_reasons(sample):
    reasons = []
    if (sample.get("register") or {}).get("execution") != "succeeded":
        reasons.append("registration_failed")
    if not (sample.get("quality") or {}).get("readable"):
        reasons.append("video_not_readable")
    if not (sample.get("source") or {}).get("sha256"):
        reasons.append("source_identity_missing")
    if sample.get("human_review_status") == "reject":
        reasons.append("parent_review_rejected")
    return reasons


def _observations(sample):
    results = (sample.get("caption") or {}).get("results") or []
    decisions = sorted({(result.get("comparison") or {}).get("decision") for result in results
                        if (result.get("comparison") or {}).get("decision")})
    screenings = [result.get("screening") for result in results
                  if isinstance(result.get("screening"), dict)]
    return {"reference_comparison": decisions[0] if len(decisions) == 1 else decisions or None,
            "reference_comparison_scope": "not_applicable_for_video_pretrain",
            "model_screening": screenings,
            "semantic_gate": (sample.get("semantic_gate") or {}).get("rows")}


def _review_state(reviews, candidate_digest, profile, scopes, required):
    if not required:
        return {"state": "not_required", "matched": 0, "expired": 0, "decisions": []}
    decisions, matched, expired = [], 0, 0
    for review in reviews or []:
        if review.get("profile") not in {profile, "all", None}:
            continue
        scope = review.get("scope") or review.get("window_id") or review.get("task_id")
        if scopes and scope not in scopes and scope not in {"all", None}:
            continue
        matched += 1
        if review.get("candidate_digest") != candidate_digest:
            expired += 1
            continue
        decisions.append(review.get("decision"))
    if "keep" in decisions:
        state = "keep"
    elif "reject" in decisions:
        state = "reject"
    elif expired and matched == expired:
        state = "expired"
    else:
        state = "pending"
    return {"state": state, "matched": matched, "expired": expired, "decisions": decisions}


def _review_reasons(state):
    return {"keep": [], "reject": ["review_rejected"], "pending": ["review_pending"],
            "expired": ["review_binding_expired"], "not_required": []}[state["state"]]


def _native_scale(items, policy):
    domains = sorted({item.get("scale_domain_id") for item in items if item.get("scale_domain_id")})
    accepted = set(policy.get("accepted_scale_domains") or [])
    return (bool(domains) and policy.get("accept_native_scale_proxy") is True
            and all(domain in accepted for domain in domains)), domains


def _metric_reasons(goals, policy):
    reasons = []
    metric_goals = [goal for goal in goals
                    if goal.get("metric_ready") is True and goal.get("goal_meters") is not None]
    if not metric_goals:
        reasons.append("metric_goal_missing")
    evidence = policy.get("metric_scale") or {}
    if evidence.get("verified") is not True or evidence.get("unit") != "m":
        reasons.append("metric_scale_unverified")
    else:
        factor = evidence.get("factor")
        if not (isinstance(factor, (int, float)) and not isinstance(factor, bool)
                and math.isfinite(factor) and factor > 0):
            reasons.append("metric_scale_invalid")
        goal_domains = {goal.get("scale_domain_id") for goal in goals if goal.get("scale_domain_id")}
        if evidence.get("scale_domain_id") not in goal_domains:
            reasons.append("metric_scale_domain_mismatch")
    target = policy.get("target_coordinate_frame")
    if target not in {"camera", "body"}:
        reasons.append("target_coordinate_frame_missing")
    elif target == "body":
        extrinsics = policy.get("body_extrinsics") or {}
        if not extrinsics:
            reasons.append("body_extrinsics_missing")
        elif extrinsics.get("verified") is not True:
            reasons.append("body_extrinsics_unverified")
        elif extrinsics.get("units") != "m":
            reasons.append("extrinsics_units_inconsistent")
        else:
            matrix = np.asarray(extrinsics.get("T_body_camera"), dtype=float) if extrinsics.get("T_body_camera") is not None else None
            if matrix is None or matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                reasons.append("body_extrinsics_invalid")
        if not any(goal.get("body_metric_ready") is True and goal.get("goal_body") is not None
                   for goal in goals):
            reasons.append("body_goal_missing")
    return reasons


def _profile(candidate, reasons, evidence):
    reasons = list(dict.fromkeys(reasons))
    return {"candidate": bool(candidate), "eligible": bool(candidate and not reasons),
            "reasons": reasons, "evidence": evidence}


def evaluate_training_eligibility(sample, geometry, windows, tasks, reviews, policy):
    policy = policy or {}
    identity = candidate_identity(sample, geometry, windows, tasks, policy)
    identity_reasons = ["candidate_identity_incomplete"] if identity["missing"] else []
    base = _base_reasons(sample)
    base_ok = not base
    parent_keep = sample.get("human_review_status") == "keep"
    training_verified = (policy.get("training_eligibility") or {}).get("verified") is True
    require_review = True
    common = {"source_sha256": (sample.get("source") or {}).get("sha256"),
              "parent_review_status": sample.get("human_review_status"),
              "quality_status": (sample.get("quality") or {}).get("status"),
              "training_eligibility": policy.get("training_eligibility")}

    pretrain_reasons = list(base) + identity_reasons
    if not parent_keep:
        pretrain_reasons.append("parent_review_pending")
    if not training_verified:
        pretrain_reasons.append("training_eligibility_unknown")
    pretrain_evidence = dict(common, **_observations(sample))

    wam_reasons = list(base) + identity_reasons
    if not parent_keep:
        wam_reasons.append("parent_review_pending")
    geometry_checks = (geometry or {}).get("checks") or {}
    geometry_ok = ((geometry or {}).get("execution") == "succeeded"
                   and (geometry or {}).get("status") != "rejected"
                   and geometry_checks.get("accepted", 0) >= 1)
    if not geometry_ok:
        wam_reasons.append("geometry_not_accepted")
    valid_windows = [window for window in windows or [] if window.get("valid")]
    if not valid_windows:
        wam_reasons.append("no_valid_wam_windows")
    scale_ok, scale_domains = _native_scale(valid_windows, policy)
    if valid_windows and not scale_ok:
        wam_reasons.append("native_scale_not_accepted")
    wam_state = _review_state(reviews, identity["candidate_digest"], "wam_camera_motion_native_v1",
                              [window.get("window_id") for window in valid_windows], require_review)
    wam_reasons.extend(_review_reasons(wam_state))
    if not training_verified:
        wam_reasons.append("training_eligibility_unknown")
    wam_evidence = dict(common, geometry_status=(geometry or {}).get("status"),
                        geometry_checks=geometry_checks,
                        valid_window_ids=[window.get("window_id") for window in valid_windows],
                        scale_domains=scale_domains, review=wam_state)

    valid_tasks = [task for task in tasks or [] if (task.get("goal") or {}).get("valid")]
    goals = [task.get("goal") for task in valid_tasks]
    instruction_records = [task.get("instruction") for task in valid_tasks
                           if isinstance(task.get("instruction"), dict)]
    admitted = [record for record in instruction_records if record.get("admitted") is True]

    def vla_reasons(profile_name, metric):
        reasons = list(base) + identity_reasons
        if not parent_keep:
            reasons.append("parent_review_pending")
        if not valid_tasks:
            reasons.append("no_valid_navigation_goal")
        elif not instruction_records:
            reasons.append("navigation_instruction_missing")
        elif not admitted:
            reasons.append("instruction_not_admitted")
        if not metric:
            scale_ok, _ = _native_scale(goals, policy)
            if valid_tasks and not scale_ok:
                reasons.append("native_scale_not_accepted")
            if any(goal.get("units") != "source_native_units" for goal in goals):
                reasons.append("native_goal_units_not_native")
        else:
            reasons.extend(_metric_reasons(goals, policy))
        scopes = [task.get("task_id") for task in valid_tasks]
        state = _review_state(reviews, identity["candidate_digest"], profile_name, scopes, require_review)
        reasons.extend(_review_reasons(state))
        if not training_verified:
            reasons.append("training_eligibility_unknown")
        return reasons, state

    native_reasons, native_state = vla_reasons("vla_goal3d_native_v1", metric=False)
    metric_reasons, metric_state = vla_reasons("vla_goal3d_metric_v1", metric=True)
    vla_evidence = dict(common, task_ids=[task.get("task_id") for task in valid_tasks],
                        goal_units=[goal.get("units") for goal in goals],
                        instruction_statuses=[record.get("instruction_status")
                                              for record in instruction_records],
                        native_review=native_state, metric_review=metric_state,
                        metric_scale=policy.get("metric_scale"),
                        target_coordinate_frame=policy.get("target_coordinate_frame"))

    vla_candidate = base_ok and bool(valid_tasks) and bool(instruction_records)
    profiles = {
        "video_pretrain": _profile(base_ok, pretrain_reasons, pretrain_evidence),
        "wam_camera_motion_native_v1": _profile(base_ok and geometry_ok and bool(valid_windows),
                                                wam_reasons, wam_evidence),
        "vla_goal3d_native_v1": _profile(vla_candidate, native_reasons, vla_evidence),
        "vla_goal3d_metric_v1": _profile(vla_candidate, metric_reasons, vla_evidence),
        "vla_control": {"candidate": False, "eligible": False,
                        "reasons": ["unsupported_missing_control_contract"],
                        "evidence": {"action_ground_truth": False,
                                     "note": "camera motion is not flight control"}},
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample.get("sample_id"),
        "candidate_digest": identity["candidate_digest"],
        "candidate_identity": {"components": identity["components"], "missing": identity["missing"]},
        "profiles": profiles,
        "missing": list(dict.fromkeys(identity["missing"] + base)),
    }

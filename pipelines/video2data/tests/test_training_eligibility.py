"""按用途判定的训练准入：父复核、派生复核、尺度与外参证据。"""
from video2data.shared.tasks.evaluation.manifest_validate.training_eligibility import (
    candidate_identity,
    evaluate_training_eligibility,
)


def sample(**overrides):
    payload = {"sample_id": "sample", "source": {"sha256": "a" * 64, "kind": "video"},
               "register": {"execution": "succeeded"},
               "quality": {"readable": True, "status": "passed"},
               "human_review_status": "keep", "training_eligible": False,
               "caption": {"results": []}, "semantic_gate": {"execution": "succeeded", "rows": []},
               "parent_manifest_sha256": "m" * 64}
    payload.update(overrides)
    return payload


def geometry(status="needs_review", accepted=1, scale_domain_id="scale_a"):
    domains = []
    if accepted:
        domains = [{"coordinate_frame_id": "domain_a", "window_id": "win_a", "status": "accepted",
                    "scale_domain_id": scale_domain_id, "scale_status": "source_native_unvalidated",
                    "metric_ground_truth": False, "origin": "vipe_estimated",
                    "rows": [{"source_frame_index": 0, "source_pts_seconds": 0.0,
                              "c2w": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                              "intrinsics": [1.0, 1.0, 0.5, 0.5]}]}]
    return {"schema_version": "geometry-quality-v1", "execution": "succeeded", "status": status,
            "domains": domains,
            "checks": {"domain_count": len(domains), "accepted": len(domains), "rejected": 0},
            "missing": []}


def windows(valid=True, scale_domain_id="scale_a"):
    if not valid:
        return [{"schema_version": "wam-window-v1", "valid": False, "window_id": "wam_x",
                 "skipped_reason": "insufficient_rows"}]
    return [{"schema_version": "wam-window-v1", "valid": True, "window_id": "wam_1",
             "coordinate_frame_id": "domain_a", "scale_domain_id": scale_domain_id,
             "scale_status": "source_native_unvalidated",
             "history_frame_indices": [0, 1, 2, 3], "future_frame_indices": [4, 5],
             "label_origin": "estimated_camera_motion"}]


def task(goal_valid=True, units="source_native_units", metric_ready=False,
         instruction=True, admitted=True):
    instruction_record = None
    if instruction:
        instruction_record = {
            "instruction": "沿街道向前飞行。", "instruction_origin": "original",
            "instruction_status": "verified" if admitted else "generated_pending_review",
            "review_status": "verified" if admitted else "pending", "admitted": admitted,
            "content_digest": "d" * 64}
    goal = {"valid": goal_valid, "goal_camera": [1.0, 0.0, 0.0], "units": units,
            "metric_ready": metric_ready,
            "goal_meters": [1.0, 0.0, 0.0] if metric_ready else None,
            "goal_body": [1.0, 0.0, 0.0] if metric_ready else None,
            "body_metric_ready": metric_ready, "scale_domain_id": "scale_a",
            "goal_frame_index": 9, "content_digest": "g" * 64}
    return {"task_id": "task_1", "sample_id": "sample", "coordinate_frame_id": "domain_a",
            "goal": goal, "instruction": instruction_record}


def policy(**overrides):
    payload = {"require_review": True, "accept_native_scale_proxy": True,
               "accepted_scale_domains": ["scale_a"],
               "training_eligibility": {"verified": True, "source": "test"},
               "metric_scale": None, "target_coordinate_frame": None, "body_extrinsics": None,
               "parent_manifest_sha256": "m" * 64, "code_manifest_sha256": "c" * 64,
               "config_sha256": "f" * 64}
    payload.update(overrides)
    return payload


def digest_for(sample_row, geometry_row, windows_rows, tasks, policy_row):
    return candidate_identity(sample_row, geometry_row, windows_rows, tasks, policy_row)["candidate_digest"]


def review(profile, decision="keep", digest=None, **extra):
    payload = {"review_id": "r1", "profile": profile, "decision": decision,
               "reviewer": "tester", "candidate_digest": digest}
    payload.update(extra)
    return payload


def test_video_pretrain_is_independent_of_trajectory(tmp_path):
    row = sample()
    result = evaluate_training_eligibility(
        row, geometry(status="rejected", accepted=0), windows(valid=False),
        [task(goal_valid=False, instruction=False)], [], policy())
    assert result["profiles"]["video_pretrain"]["eligible"] is True
    assert result["profiles"]["video_pretrain"]["candidate"] is True
    wam = result["profiles"]["wam_camera_motion_native_v1"]
    assert wam["eligible"] is False
    assert wam["candidate"] is False
    assert "geometry_not_accepted" in wam["reasons"]


def test_derived_reviews_are_bound_to_candidate_identity():
    row, geo, wins, tasks, pol = sample(), geometry(), windows(), [task()], policy()
    result = evaluate_training_eligibility(row, geo, wins, tasks, [], pol)
    assert result["profiles"]["video_pretrain"]["eligible"] is True
    for name in ("wam_camera_motion_native_v1", "vla_goal3d_native_v1"):
        assert result["profiles"][name]["eligible"] is False
        assert "review_pending" in result["profiles"][name]["reasons"]

    expired = evaluate_training_eligibility(
        row, geo, wins, tasks,
        [review("wam_camera_motion_native_v1", digest="0" * 64, window_id="wam_1")], pol)
    assert "review_binding_expired" in expired["profiles"]["wam_camera_motion_native_v1"]["reasons"]

    digest = result["candidate_digest"]
    bound = evaluate_training_eligibility(
        row, geo, wins, tasks,
        [review("wam_camera_motion_native_v1", digest=digest, window_id="wam_1"),
         review("vla_goal3d_native_v1", digest=digest, task_id="task_1")], pol)
    assert bound["profiles"]["wam_camera_motion_native_v1"]["eligible"] is True
    assert bound["profiles"]["vla_goal3d_native_v1"]["eligible"] is True


def test_reject_and_pending_reviews_deny_strict_eligibility():
    row, geo, wins, tasks, pol = sample(), geometry(), windows(), [task()], policy()
    digest = digest_for(row, geo, wins, tasks, pol)
    rejected = evaluate_training_eligibility(
        row, geo, wins, tasks,
        [review("wam_camera_motion_native_v1", decision="reject", digest=digest, window_id="wam_1")], pol)
    assert rejected["profiles"]["wam_camera_motion_native_v1"]["eligible"] is False
    assert "review_rejected" in rejected["profiles"]["wam_camera_motion_native_v1"]["reasons"]

    pending = evaluate_training_eligibility(
        row, geo, wins, tasks,
        [review("wam_camera_motion_native_v1", decision="pending", digest=digest, window_id="wam_1")], pol)
    assert "review_pending" in pending["profiles"]["wam_camera_motion_native_v1"]["reasons"]


def test_unknown_training_eligibility_allows_candidates_only():
    row, geo, wins, tasks = sample(), geometry(), windows(), [task()]
    pol = policy(training_eligibility={"verified": False})
    digest = digest_for(row, geo, wins, tasks, pol)
    result = evaluate_training_eligibility(
        row, geo, wins, tasks,
        [review("wam_camera_motion_native_v1", digest=digest, window_id="wam_1"),
         review("vla_goal3d_native_v1", digest=digest, task_id="task_1")], pol)
    for name in ("video_pretrain", "wam_camera_motion_native_v1", "vla_goal3d_native_v1"):
        assert result["profiles"][name]["eligible"] is False
        assert "training_eligibility_unknown" in result["profiles"][name]["reasons"]
        assert result["profiles"][name]["candidate"] is True


def test_native_and_metric_profiles_are_strictly_isolated():
    row, geo, wins = sample(), geometry(), windows()
    native_task = task(units="source_native_units", metric_ready=False)
    pol = policy()
    digest = digest_for(row, geo, wins, [native_task], pol)
    result = evaluate_training_eligibility(
        row, geo, wins, [native_task],
        [review("vla_goal3d_native_v1", digest=digest, task_id="task_1")], pol)
    assert result["profiles"]["vla_goal3d_native_v1"]["eligible"] is True
    metric = result["profiles"]["vla_goal3d_metric_v1"]
    assert metric["eligible"] is False
    assert "metric_goal_missing" in metric["reasons"] or "metric_scale_unverified" in metric["reasons"]

    metric_task = task(units="m", metric_ready=True)
    pol = policy(metric_scale={"verified": True, "scale_domain_id": "scale_other",
                               "unit": "m", "factor": 1.0, "source": "test"})
    digest = digest_for(row, geo, wins, [metric_task], pol)
    result = evaluate_training_eligibility(
        row, geo, wins, [metric_task],
        [review("vla_goal3d_metric_v1", digest=digest, task_id="task_1")], pol)
    assert "metric_scale_domain_mismatch" in result["profiles"]["vla_goal3d_metric_v1"]["reasons"]


def test_metric_profile_requires_target_frame_and_body_extrinsics():
    row, geo, wins = sample(), geometry(), windows()
    metric_task = task(units="m", metric_ready=True)
    metric_scale = {"verified": True, "scale_domain_id": "scale_a", "unit": "m",
                    "factor": 1.0, "source": "test"}
    pol = policy(metric_scale=metric_scale, target_coordinate_frame=None)
    digest = digest_for(row, geo, wins, [metric_task], pol)
    result = evaluate_training_eligibility(
        row, geo, wins, [metric_task],
        [review("vla_goal3d_metric_v1", digest=digest, task_id="task_1")], pol)
    assert "target_coordinate_frame_missing" in result["profiles"]["vla_goal3d_metric_v1"]["reasons"]

    pol = policy(metric_scale=metric_scale, target_coordinate_frame="body")
    digest = digest_for(row, geo, wins, [metric_task], pol)
    result = evaluate_training_eligibility(
        row, geo, wins, [metric_task],
        [review("vla_goal3d_metric_v1", digest=digest, task_id="task_1")], pol)
    assert "body_extrinsics_missing" in result["profiles"]["vla_goal3d_metric_v1"]["reasons"]

    pol = policy(metric_scale=metric_scale, target_coordinate_frame="body",
                 body_extrinsics={"T_body_camera": [[1, 0, 0, 0.1], [0, 1, 0, 0],
                                                    [0, 0, 1, 0], [0, 0, 0, 1]],
                                  "units": "m", "verified": True})
    digest = digest_for(row, geo, wins, [metric_task], pol)
    result = evaluate_training_eligibility(
        row, geo, wins, [metric_task],
        [review("vla_goal3d_metric_v1", digest=digest, task_id="task_1")], pol)
    assert result["profiles"]["vla_goal3d_metric_v1"]["eligible"] is True


def test_native_scale_proxy_requires_explicit_acceptance():
    row, geo, wins, tasks = sample(), geometry(), windows(), [task()]
    digest = digest_for(row, geo, wins, tasks, policy(accept_native_scale_proxy=False))
    result = evaluate_training_eligibility(
        row, geo, wins, tasks,
        [review("wam_camera_motion_native_v1", digest=digest, window_id="wam_1"),
         review("vla_goal3d_native_v1", digest=digest, task_id="task_1")],
        policy(accept_native_scale_proxy=False))
    assert "native_scale_not_accepted" in result["profiles"]["wam_camera_motion_native_v1"]["reasons"]
    assert "native_scale_not_accepted" in result["profiles"]["vla_goal3d_native_v1"]["reasons"]

    result = evaluate_training_eligibility(
        row, geo, wins, tasks,
        [review("wam_camera_motion_native_v1", digest=digest, window_id="wam_1")],
        policy(accepted_scale_domains=[]))
    assert "native_scale_not_accepted" in result["profiles"]["wam_camera_motion_native_v1"]["reasons"]


def test_vla_control_is_always_unsupported():
    result = evaluate_training_eligibility(sample(), geometry(), windows(), [task()], [], policy())
    control = result["profiles"]["vla_control"]
    assert control["eligible"] is False
    assert control["candidate"] is False
    assert control["reasons"] == ["unsupported_missing_control_contract"]


def test_caption_alone_does_not_admit_navigation_instruction():
    row, geo, wins = sample(), geometry(), windows()
    without_instruction = task(instruction=False)
    without_instruction["caption"] = "场景描述，不是导航指令。"
    pol = policy()
    digest = digest_for(row, geo, wins, [without_instruction], pol)
    result = evaluate_training_eligibility(
        row, geo, wins, [without_instruction],
        [review("vla_goal3d_native_v1", digest=digest, task_id="task_1")], pol)
    assert "navigation_instruction_missing" in result["profiles"]["vla_goal3d_native_v1"]["reasons"]

    unadmitted = task(admitted=False)
    digest = digest_for(row, geo, wins, [unadmitted], pol)
    result = evaluate_training_eligibility(
        row, geo, wins, [unadmitted],
        [review("vla_goal3d_native_v1", digest=digest, task_id="task_1")], pol)
    assert "instruction_not_admitted" in result["profiles"]["vla_goal3d_native_v1"]["reasons"]


def test_reference_conflicts_are_recorded_not_rewritten():
    row = sample(caption={"results": [{"comparison": {"decision": "inconsistent"},
                                     "screening": {"effective_decision": "needs_review"}}]},
                 semantic_gate={"execution": "succeeded",
                                "rows": [{"effective_decision": "uncertain"}]})
    result = evaluate_training_eligibility(
        row, geometry(status="rejected", accepted=0), windows(valid=False), [], [], policy())
    evidence = result["profiles"]["video_pretrain"]["evidence"]
    assert evidence["reference_comparison"] == "inconsistent"
    assert evidence["reference_comparison_scope"] == "not_applicable_for_video_pretrain"
    assert evidence["model_screening"] == [{"effective_decision": "needs_review"}]
    assert row["caption"]["results"][0]["comparison"]["decision"] == "inconsistent"


def test_require_review_false_cannot_grant_strict_eligibility():
    row, geo, wins, tasks = sample(), geometry(), windows(), [task()]
    result = evaluate_training_eligibility(row, geo, wins, tasks, [],
                                           policy(require_review=False))
    for name in ("wam_camera_motion_native_v1", "vla_goal3d_native_v1"):
        assert result["profiles"][name]["eligible"] is False
        assert "review_pending" in result["profiles"][name]["reasons"]


def test_native_profile_rejects_metric_goal_units():
    row, geo, wins = sample(), geometry(), windows()
    metric_task = task(units="m", metric_ready=True)
    pol = policy()
    digest = digest_for(row, geo, wins, [metric_task], pol)
    result = evaluate_training_eligibility(
        row, geo, wins, [metric_task],
        [review("vla_goal3d_native_v1", digest=digest, task_id="task_1")], pol)
    assert "native_goal_units_not_native" in result["profiles"]["vla_goal3d_native_v1"]["reasons"]


def test_parent_reject_denies_all_trainable_profiles():
    result = evaluate_training_eligibility(
        sample(human_review_status="reject"), geometry(), windows(), [task()], [], policy())
    for name in ("video_pretrain", "wam_camera_motion_native_v1",
                 "vla_goal3d_native_v1", "vla_goal3d_metric_v1"):
        assert result["profiles"][name]["candidate"] is False
        assert "parent_review_rejected" in result["profiles"][name]["reasons"]

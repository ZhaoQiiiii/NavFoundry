"""导航目标点与回顾性指令：坐标、尺度、外参与审核状态。"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from video2data.common.storage.local import read_json, sha256
from video2data.tasks.alignment.camera_pose_estimate.geometry_quality import check_geometry
from video2data.tasks.annotation.task_annotate import navigation_goal
from video2data.tasks.annotation.task_annotate.navigation_goal import (
    annotate_navigation_tasks,
    build_navigation_goals,
)


def media(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"navigation-goal-fixture")
    return {"video_path": str(video), "video_sha256": sha256(video),
            "image_size": {"width": 640, "height": 480}, "intrinsics_units": "pixels",
            "source_reference": {"sample_id": "sample", "source_sha256": sha256(video)}}


def matrix(translation=(0.0, 0.0, 0.0), rotation=None):
    value = np.eye(4)
    if rotation is not None:
        value[:3, :3] = rotation
    value[:3, 3] = translation
    return value.tolist()


def geometry(tmp_path, matrices, window_id="w1", start=0, end=None, shots=None, windows=None):
    pts = [index * 0.1 for index in range(len(matrices))]
    if shots is not None:
        pts = [index * 0.1 for index in range(max(shot["end_frame_exclusive"] for shot in shots))]
        payload = dict(execution="succeeded", origin="vipe_estimated",
                       camera_axes="OpenCV_right_down_forward", pose_format="c2w_4x4",
                       intrinsics_units="pixels", scale="source_native_unvalidated",
                       metric_ground_truth=False, rows=[], shots=shots)
        return check_geometry(payload, pts, windows or [], media(tmp_path), {})
    rows = [{"source_frame_index": index, "source_pts_seconds": pts[index], "c2w": value,
             "position": [value[0][3], value[1][3], value[2][3]],
             "intrinsics": [500.0, 500.0, 320.0, 240.0]}
            for index, value in enumerate(matrices)]
    window = {"window_id": window_id, "start_frame": start,
              "end_frame_exclusive": end if end is not None else len(matrices)}
    payload = dict(execution="succeeded", origin="vipe_estimated",
                   camera_axes="OpenCV_right_down_forward", pose_format="c2w_4x4",
                   intrinsics_units="pixels", scale="source_native_unvalidated",
                   metric_ground_truth=False, window_id=window_id, start_frame=start,
                   end_frame_exclusive=window["end_frame_exclusive"], rows=rows)
    return check_geometry(payload, pts, [window], media(tmp_path), {})


def task(domain_id, **overrides):
    payload = {"task_id": "task_1", "sample_id": "sample", "coordinate_frame_id": domain_id,
               "task_start_frame": 0, "task_end_frame": 10}
    payload.update(overrides)
    return payload


def test_anchors_share_terminal_identity_but_local_goals_change(tmp_path):
    matrices = [matrix((float(index), 0.0, 0.0)) for index in range(10)]
    geometry_result = geometry(tmp_path, matrices)
    domain_id = geometry_result["domains"][0]["coordinate_frame_id"]
    goals = build_navigation_goals(geometry_result, [task(domain_id)], [0, 3, 7], {})
    assert len(goals) == 3
    assert all(goal["valid"] for goal in goals)
    assert {goal["goal_frame_index"] for goal in goals} == {9}
    assert {goal["goal_origin"] for goal in goals} == {"hindsight_terminal"}
    assert [goal["goal_camera"] for goal in goals] == [[9.0, 0.0, 0.0],
                                                      [6.0, 0.0, 0.0],
                                                      [2.0, 0.0, 0.0]]


def test_pure_rotation_and_known_translation(tmp_path):
    rotation = np.asarray(matrix(rotation=np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])))[:3, :3]
    geometry_result = geometry(tmp_path, [matrix(rotation=rotation), matrix()])
    domain_id = geometry_result["domains"][0]["coordinate_frame_id"]
    goals = build_navigation_goals(geometry_result, [task(domain_id, task_end_frame=2)], [0], {})
    np.testing.assert_allclose(goals[0]["goal_camera"], [0.0, 0.0, 0.0], atol=1e-9)

    geometry_result = geometry(tmp_path, [matrix(), matrix((1.0, 2.0, 3.0))])
    domain_id = geometry_result["domains"][0]["coordinate_frame_id"]
    goals = build_navigation_goals(geometry_result, [task(domain_id, task_end_frame=2)], [0], {})
    np.testing.assert_allclose(goals[0]["goal_camera"], [1.0, 2.0, 3.0], atol=1e-9)


def test_common_world_transform_does_not_change_local_goals(tmp_path):
    matrices = [matrix((float(index), 0.0, 0.0)) for index in range(10)]
    transform = np.asarray(matrix((3.0, -2.0, 5.0),
                                  np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])))
    transformed = [(transform @ np.asarray(value)).tolist() for value in matrices]
    first = geometry(tmp_path, matrices)
    second = geometry(tmp_path, transformed)
    goals_a = build_navigation_goals(first, [task(first["domains"][0]["coordinate_frame_id"])], [0, 3], {})
    goals_b = build_navigation_goals(second, [task(second["domains"][0]["coordinate_frame_id"])], [0, 3], {})
    for left, right in zip(goals_a, goals_b):
        np.testing.assert_allclose(left["goal_camera"], right["goal_camera"], atol=1e-9)


def test_cross_domain_endpoint_is_rejected(tmp_path):
    pts = [index * 0.1 for index in range(20)]
    windows = [{"window_id": "a", "start_frame": 0, "end_frame_exclusive": 10},
               {"window_id": "b", "start_frame": 10, "end_frame_exclusive": 20}]
    shots = [
        dict(window_id="a", execution="succeeded", intrinsics_units="pixels",
             start_frame=0, end_frame_exclusive=10,
             rows=[{"source_frame_index": 0, "source_pts_seconds": pts[0], "c2w": matrix(),
                    "position": [0, 0, 0], "intrinsics": [500.0, 500.0, 320.0, 240.0]}]),
        dict(window_id="b", execution="succeeded", intrinsics_units="pixels",
             start_frame=10, end_frame_exclusive=20,
             rows=[{"source_frame_index": 10, "source_pts_seconds": pts[10],
                    "c2w": matrix((1.0, 0.0, 0.0)), "position": [1, 0, 0],
                    "intrinsics": [500.0, 500.0, 320.0, 240.0]}]),
    ]
    geometry_result = geometry(tmp_path, [], shots=shots, windows=windows)
    domain_id = geometry_result["domains"][0]["coordinate_frame_id"]
    goals = build_navigation_goals(geometry_result, [task(domain_id, goal_frame_index=10)], [0], {})
    assert goals[0]["valid"] is False
    assert goals[0]["reason"] == "cross_domain_goal"


def test_window_tail_is_not_used_as_the_task_goal(tmp_path):
    matrices = [matrix((float(index), 0.0, 0.0)) for index in range(10)]
    geometry_result = geometry(tmp_path, matrices)
    domain_id = geometry_result["domains"][0]["coordinate_frame_id"]
    goals = build_navigation_goals(
        geometry_result, [task(domain_id, window_endpoint_frame=5)], [0], {})
    assert goals[0]["goal_frame_index"] == 9
    assert goals[0]["goal_frame_index"] != 5


def test_hindsight_terminal_has_no_success_or_reachability_labels(tmp_path):
    geometry_result = geometry(tmp_path, [matrix((float(index), 0.0, 0.0)) for index in range(3)])
    domain_id = geometry_result["domains"][0]["coordinate_frame_id"]
    goal = build_navigation_goals(geometry_result, [task(domain_id, task_end_frame=3)], [0], {})[0]
    assert goal["task_success"] == "unknown"
    assert goal["reachability"] == "unknown"
    assert goal["strict_eligible"] is False


def test_unknown_scale_only_produces_native_candidates(tmp_path):
    geometry_result = geometry(tmp_path, [matrix((float(index), 0.0, 0.0)) for index in range(3)])
    domain_id = geometry_result["domains"][0]["coordinate_frame_id"]
    goal = build_navigation_goals(geometry_result, [task(domain_id, task_end_frame=3)], [0], {})[0]
    assert goal["units"] == "source_native_units"
    assert goal["metric_ready"] is False
    assert goal["goal_meters"] is None
    assert "metric_scale_unverified" in goal["missing"]


def test_verified_scale_and_extrinsics_use_consistent_units(tmp_path):
    geometry_result = geometry(tmp_path, [matrix((float(index), 0.0, 0.0)) for index in range(10)])
    domain = geometry_result["domains"][0]
    extrinsics = matrix((0.1, 0.0, 0.0))
    policy = {"scale": {"factor": 2.0, "unit": "m", "verified": True,
                        "scale_domain_id": domain["scale_domain_id"], "source": "test"},
              "body_extrinsics": {"T_body_camera": extrinsics, "units": "m",
                                  "verified": True, "source": "test"}}
    goal = build_navigation_goals(geometry_result, [task(domain["coordinate_frame_id"])], [0], policy)[0]
    assert goal["units"] == "m"
    assert goal["metric_ready"] is True
    np.testing.assert_allclose(goal["goal_meters"], [18.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(goal["goal_body"], [18.1, 0.0, 0.0], atol=1e-9)
    assert goal["body_metric_ready"] is True


def test_missing_extrinsics_are_not_replaced_by_identity(tmp_path):
    geometry_result = geometry(tmp_path, [matrix((float(index), 0.0, 0.0)) for index in range(10)])
    domain = geometry_result["domains"][0]
    scale = {"factor": 2.0, "unit": "m", "verified": True,
             "scale_domain_id": domain["scale_domain_id"], "source": "test"}
    goal = build_navigation_goals(geometry_result, [task(domain["coordinate_frame_id"])], [0],
                                  {"scale": scale})[0]
    assert goal["goal_body"] is None
    assert "body_extrinsics_missing" in goal["missing"]

    unverified = dict(scale)
    goal = build_navigation_goals(geometry_result, [task(domain["coordinate_frame_id"])], [0],
                                  {"scale": scale,
                                   "body_extrinsics": {"T_body_camera": matrix(), "units": "m",
                                                       "verified": False}})[0]
    assert "body_extrinsics_unverified" in goal["missing"]

    inconsistent = {"T_body_camera": matrix(), "units": "cm", "verified": True}
    goal = build_navigation_goals(geometry_result, [task(domain["coordinate_frame_id"])], [0],
                                  {"scale": scale, "body_extrinsics": inconsistent})[0]
    assert "extrinsics_units_inconsistent" in goal["missing"]

    goal = build_navigation_goals(geometry_result, [task(domain["coordinate_frame_id"])], [0],
                                  {"body_extrinsics": {"T_body_camera": matrix(), "units": "m",
                                                       "verified": True}})[0]
    assert goal["goal_body"] is None
    assert "body_extrinsics_requires_metric_scale" in goal["missing"]


def test_scale_requires_matching_domain_and_metric_unit(tmp_path):
    geometry_result = geometry(tmp_path, [matrix((float(index), 0.0, 0.0)) for index in range(10)])
    domain = geometry_result["domains"][0]
    task_row = task(domain["coordinate_frame_id"])
    base = {"verified": True, "factor": 2.0, "unit": "m", "source": "test"}
    goal = build_navigation_goals(geometry_result, [task_row], [0], {"scale": base})[0]
    assert goal["metric_ready"] is False
    assert "scale_domain_missing" in goal["missing"]

    bad_unit = dict(base, scale_domain_id=domain["scale_domain_id"], unit="cm")
    goal = build_navigation_goals(geometry_result, [task_row], [0], {"scale": bad_unit})[0]
    assert goal["metric_ready"] is False
    assert "scale_unit_not_metric" in goal["missing"]

    good = dict(base, scale_domain_id=domain["scale_domain_id"])
    goal = build_navigation_goals(geometry_result, [task_row], [0], {"scale": good})[0]
    assert goal["metric_ready"] is True


def test_scale_evidence_from_another_domain_is_not_applied(tmp_path):
    geometry_result = geometry(tmp_path, [matrix((float(index), 0.0, 0.0)) for index in range(3)])
    domain = geometry_result["domains"][0]
    policy = {"scale": {"factor": 2.0, "unit": "m", "verified": True,
                        "scale_domain_id": "scale_other", "source": "test"}}
    goal = build_navigation_goals(geometry_result, [task(domain["coordinate_frame_id"],
                                                        task_end_frame=3)], [0], policy)[0]
    assert goal["metric_ready"] is False
    assert "scale_domain_mismatch" in goal["missing"]


class FakeModel:
    calls = []
    content = ""
    fail = False

    def __init__(self, config):
        self.config = config
        self.receipts = [{"client_request_id": "fake"}]
        FakeModel.calls.append(config)

    def post(self, payload, context=None):
        if FakeModel.fail:
            raise RuntimeError("shared_http_500")
        return {"model": self.config["model"],
                "choices": [{"message": {"content": FakeModel.content}}]}


def video_media(tmp_path):
    from video2data.common.io.video import probe
    video = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=64x64:rate=10:duration=1.0", "-c:v", "libx264",
                    "-threads", "1", "-pix_fmt", "yuv420p", str(video)], check=True)
    _, pts = probe(video)
    digest = sha256(video)
    return {"video_path": str(video), "video_sha256": digest, "pts": pts,
            "source_reference": {"sample_id": "sample", "source_sha256": digest}}


MODEL = {"mode": "shared", "endpoint": "http://127.0.0.1:9/v1/chat/completions",
         "model": "fake-vlm", "revision": "r1", "sample_fps": 8, "max_frames": 24}


def navigation_task(**overrides):
    payload = {"task_id": "task_1", "sample_id": "sample", "task_start_frame": 0,
               "task_end_frame": 10, "history_frame_indices": [0, 1]}
    payload.update(overrides)
    return payload


@pytest.fixture(autouse=True)
def reset_fake_model():
    FakeModel.calls = []
    FakeModel.content = ""
    FakeModel.fail = False
    yield


def test_verified_original_instruction_needs_no_model_call(tmp_path, monkeypatch):
    class ExplodingModel:
        def __init__(self, config):
            raise AssertionError("model must not be called")

    monkeypatch.setattr(navigation_goal, "SharedModelClient", ExplodingModel)
    task = navigation_task(instruction="沿街道向前飞行。", instruction_verified=True)
    result = annotate_navigation_tasks([task], video_media(tmp_path), MODEL, tmp_path / "out")[0]
    assert result["instruction"] == "沿街道向前飞行。"
    assert result["instruction_origin"] == "original"
    assert result["review_status"] == "verified"
    assert result["admitted"] is True


def test_generated_instruction_is_pending_and_reuses_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(navigation_goal, "SharedModelClient", FakeModel)
    FakeModel.content = json.dumps({"instruction": "沿街道向前飞行，最后停在路口上方。",
                                    "evidence_frames": [0, 5, 9]})
    task = navigation_task()
    output = tmp_path / "out"
    result = annotate_navigation_tasks([task], video_media(tmp_path), MODEL, output)[0]
    assert result["execution"] == "succeeded"
    assert result["instruction_origin"] == "hindsight_generated"
    assert result["review_status"] == "pending"
    assert result["admitted"] is False
    assert result["evidence_scope"] == "offline_task_range"
    assert result["training_input_frame_indices"] == [0, 1]
    assert set(result["evidence_frames"]) <= set(range(10))
    assert (output / "task_1/request.json").is_file()
    assert (output / "task_1/response.json").is_file()
    calls = len(FakeModel.calls)
    again = annotate_navigation_tasks([task], video_media(tmp_path), MODEL, output)[0]
    assert again["instruction"] == result["instruction"]
    assert len(FakeModel.calls) == calls


def test_caption_alone_is_not_a_navigation_instruction(tmp_path, monkeypatch):
    monkeypatch.setattr(navigation_goal, "SharedModelClient", FakeModel)
    FakeModel.fail = True
    task = navigation_task(caption="这是一段场景描述，不是导航指令。")
    result = annotate_navigation_tasks([task], video_media(tmp_path), MODEL, tmp_path / "out")[0]
    assert result["execution"] == "failed"
    assert result["instruction"] is None
    assert result["admitted"] is False
    assert result["reason"] == "shared_http_500"


def test_invalid_model_response_is_recorded_as_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(navigation_goal, "SharedModelClient", FakeModel)
    FakeModel.content = json.dumps({"instruction": "", "evidence_frames": [0]})
    result = annotate_navigation_tasks([navigation_task()], video_media(tmp_path), MODEL,
                                       tmp_path / "out")[0]
    assert result["execution"] == "failed"
    assert result["reason"] == "instruction_schema_invalid"
    assert result["instruction"] is None


def test_goal_and_instruction_digests_change_with_content(tmp_path):
    geometry_result = geometry(tmp_path, [matrix((float(index), 0.0, 0.0)) for index in range(9)])
    domain_id = geometry_result["domains"][0]["coordinate_frame_id"]
    first = build_navigation_goals(geometry_result, [task(domain_id, task_end_frame=9)], [0], {})[0]
    second = build_navigation_goals(geometry_result, [task(domain_id, task_end_frame=8)], [0], {})[0]
    assert first["content_digest"] != second["content_digest"]

    first_instruction = annotate_navigation_tasks(
        [navigation_task(instruction="沿街道向前飞行。")], {}, MODEL, tmp_path / "a")[0]
    second_instruction = annotate_navigation_tasks(
        [navigation_task(instruction="沿街道向前飞行。", instruction_verified=True)],
        {}, MODEL, tmp_path / "b")[0]
    assert first_instruction["content_digest"] != second_instruction["content_digest"]


def test_stale_receipt_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(navigation_goal, "SharedModelClient", FakeModel)
    FakeModel.content = json.dumps({"instruction": "沿街道向前飞行到路口。",
                                    "evidence_frames": [0, 5, 9]})
    output = tmp_path / "out"
    annotate_navigation_tasks([navigation_task()], video_media(tmp_path), MODEL, output)
    with pytest.raises(ValueError, match="annotation_receipt_does_not_match_task"):
        annotate_navigation_tasks([navigation_task(task_end_frame=9)], video_media(tmp_path),
                                  MODEL, output)


def test_instruction_request_disables_supported_thinking():
    payload = navigation_goal._payload(dict(MODEL, supports_chat_template_kwargs=True), [], [])
    assert payload.get("chat_template_kwargs") == {"enable_thinking": False}
    assert "chat_template_kwargs" not in navigation_goal._payload(MODEL, [], [])


@pytest.mark.parametrize("status", ["no_visible_goal", "insufficient_evidence"])
def test_instruction_conflicting_with_evidence_status_is_not_accepted(status):
    raw = json.dumps({"instruction": "沿街道向前走到路口。", "status": status,
                      "evidence_frames": [0, 5]})
    with pytest.raises(ValueError, match="instruction_status_conflict"):
        navigation_goal._parse_response(raw, {0, 5})


def test_instruction_requires_evidence_frames():
    with pytest.raises(ValueError, match="instruction_evidence_required"):
        navigation_goal._parse_response(json.dumps({"instruction": "沿街道向前走到路口。",
                                                   "status": "generated", "evidence_frames": []}), {0})

"""Tests for the segment-based captioning operators.

No network or real video decoding: the VLM client is stubbed and frames are
fake PNG files on disk. Validates the segment-frame resolver, the uniform
subset helper, and (in later additions) the locomotion / manipulation operators'
segment-level output schema and validity semantics.
"""

import json
from pathlib import Path

import pytest

from wm_pipeline.tasks.annotation.caption.utils import frames as fs
from wm_pipeline.tasks.annotation.caption.client.vlm_client import VLMClient
from wm_pipeline.tasks.annotation.caption.server.config import resolve_endpoint
from wm_pipeline.tasks.annotation.caption.locomotion import LocomotionCaptionTask
from wm_pipeline.tasks.annotation.caption.manipulation import ManipulationCaptionTask

DEFAULT_INPUT_PATH = Path("/manifold-obs/world_model_data/self_built/UE/test/teat.json")


# ---------------------------------------------------------------------------
# shared helpers (used by operator tests added in later work)
# ---------------------------------------------------------------------------

class FakeClient:
    """Stub VLMClient: frame turn -> 'EN caption N'; text turn -> '中文...'."""

    def __init__(self):
        self.max_image_side = 720
        self.jpeg_quality = 90
        self.text_model = "fake-text"
        self.translate_temperature = 0.2
        self.translate_max_tokens = 1024
        self.caption_calls = 0
        self.translate_calls = 0
        self.systems_seen = []

    def call_vlm(self, system_prompt, user_text, *, frame_paths=None, model=None,
                 temperature=None, max_tokens=None, parse=None, empty_error="empty"):
        if frame_paths is not None:
            self.caption_calls += 1
            self.systems_seen.append(system_prompt)
            return f"EN caption {self.caption_calls}"
        self.translate_calls += 1
        return f"中文{user_text}"


def _put_frames(out_dir, stem, seg_id, n):
    d = out_dir / "frames" / stem / seg_id
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (d / f"{i:08d}.png").write_bytes(b"x")


def _seg(seg_id, s, e, is_valid=True):
    return {"segment_id": seg_id, "start_idx": s, "end_idx": e, "is_valid": is_valid}


_RUNTIME = dict(num_workers=1, device="cpu", workers_per_gpu=1, overwrite=False)


def _loco(tmp_path, **kw):
    kw.setdefault("runtime", _RUNTIME)
    kw.setdefault("vlm", dict(type="local", model="fake"))  # _client overridden; never resolved
    kw.setdefault("prompt_fields", dict(task=[], subtask=["comprehensive_narrative", "scene_static"]))
    kw.setdefault("camera_pose", dict(use_trajectory_hint=False))
    return LocomotionCaptionTask(input_path=DEFAULT_INPUT_PATH, output_path=tmp_path, **kw)


def _manip(tmp_path, **kw):
    kw.setdefault("runtime", _RUNTIME)
    kw.setdefault("vlm", dict(type="local", model="fake"))
    kw.setdefault("prompt_fields", dict(task=["task_text"], subtask=["subtask_text"]))
    return ManipulationCaptionTask(input_path=DEFAULT_INPUT_PATH, output_path=tmp_path, **kw)


# ---------------------------------------------------------------------------
# server config
# ---------------------------------------------------------------------------

def test_resolve_endpoint_requires_api_keys():
    with pytest.raises(ValueError):
        resolve_endpoint("api", "qwen3.5-plus")


def test_resolve_endpoint_override_keys():
    ep = resolve_endpoint("api", "qwen3.5-plus", api_keys=["sk-1", "sk-2"])
    assert ep["api_keys"] == ["sk-1", "sk-2"]
    assert ep["model"] == "qwen3.5-plus"


def test_resolve_endpoint_unknown_model():
    with pytest.raises(ValueError):
        resolve_endpoint("api", "does-not-exist", api_keys=["k"])


def test_resolve_endpoint_local_allows_empty_keys():
    ep = resolve_endpoint("local", "qwen3.5-9B")
    assert ep["api_keys"] == []


# ---------------------------------------------------------------------------
# VLMClient round-robin
# ---------------------------------------------------------------------------

def test_round_robin_keys():
    client = VLMClient(url="http://x", model="m", api_keys=["a", "b", "c"])
    picks = [client._next_key() for _ in range(7)]
    assert picks == ["a", "b", "c", "a", "b", "c", "a"]


def test_no_keys_returns_none():
    client = VLMClient(url="http://x", model="m", api_keys=[])
    assert client._next_key() is None


# ---------------------------------------------------------------------------
# utils.frames: segment frame resolution
# ---------------------------------------------------------------------------

def test_segment_frames_sorted(tmp_path):
    d = tmp_path / "frames" / "vid" / "clip_0000"
    d.mkdir(parents=True)
    for i in (2, 0, 1):
        (d / f"{i:08d}.png").write_bytes(b"x")
    item = {"video_path": "/x/vid.mp4", "video_id": "vid"}
    out = fs.segment_frames(tmp_path, item, {"segment_id": "clip_0000"})
    assert [p.name for p in out] == ["00000000.png", "00000001.png", "00000002.png"]


def test_segment_frames_uses_video_id_when_present(tmp_path):
    # md5 identity: dir is keyed by video_id, not the basename.
    d = tmp_path / "frames" / "md5abc" / "clip_0000"
    d.mkdir(parents=True)
    (d / "00000000.png").write_bytes(b"x")
    item = {"video_path": "/x/vid.mp4", "video_id": "md5abc"}
    out = fs.segment_frames(tmp_path, item, {"segment_id": "clip_0000"})
    assert [p.name for p in out] == ["00000000.png"]


def test_segment_frames_missing_dir(tmp_path):
    assert fs.segment_frames(tmp_path, {"video_path": "/x/vid.mp4", "video_id": "vid"}, {"segment_id": "clip_9"}) == []


def test_segment_frames_no_segment_id(tmp_path):
    assert fs.segment_frames(tmp_path, {"video_path": "/x/vid.mp4"}, {}) == []


def test_uniform_subset():
    items = [Path(f"{i}.png") for i in range(10)]
    assert fs.uniform_subset(items, 0) == items
    assert fs.uniform_subset(items, 20) == items
    assert fs.uniform_subset(items, 1) == [Path("5.png")]
    assert fs.uniform_subset(items, 3) == [Path("0.png"), Path("4.png"), Path("9.png")]


# ---------------------------------------------------------------------------
# Locomotion (segment-level)
# ---------------------------------------------------------------------------

def test_locomotion_segment_schema(tmp_path):
    stem = "vid"
    _put_frames(tmp_path, stem, "clip_0000", 3)
    _put_frames(tmp_path, stem, "clip_0001", 3)
    task = _loco(tmp_path)
    task._client = FakeClient()
    item = {"video_path": f"/x/{stem}.mp4", "video_id": stem,
            "segments": [_seg("clip_0000", 0, 39), _seg("clip_0001", 40, 79)]}
    assert task.process_once(item) is item
    data = json.loads((tmp_path / "output" / f"{stem}.json").read_text())
    sec = data["caption_locomotion"]
    assert sec["task_text"] == "" and sec["task_text_zh"] == ""
    assert [s["segment_id"] for s in sec["segments"]] == ["clip_0000", "clip_0001"]
    s0 = sec["segments"][0]
    assert s0["start_idx"] == 0 and s0["end_idx"] == 39
    assert s0["comprehensive_narrative"].startswith("EN caption")
    assert s0["comprehensive_narrative_zh"].startswith("中文")
    assert s0["scene_static"].startswith("EN caption")
    info = json.loads((tmp_path / "log" / "info" / f"{stem}.json").read_text())
    assert info["annotation_info"]["caption_locomotion"] == {
        "type": "locomotion", "is_valid": True, "invalid_reason": "",
        "segments": [
            {"segment_id": "clip_0000", "is_valid": True, "invalid_reason": ""},
            {"segment_id": "clip_0001", "is_valid": True, "invalid_reason": ""}]}


def test_locomotion_configurable_fields(tmp_path):
    stem = "vid"
    _put_frames(tmp_path, stem, "clip_0000", 2)
    task = _loco(tmp_path, prompt_fields=dict(task=[], subtask=["comprehensive_narrative"]))
    task._client = FakeClient()
    item = {"video_path": f"/x/{stem}.mp4", "video_id": stem, "segments": [_seg("clip_0000", 0, 39)]}
    task.process_once(item)
    seg = json.loads((tmp_path / "output" / f"{stem}.json").read_text())["caption_locomotion"]["segments"][0]
    assert "comprehensive_narrative" in seg and "scene_static" not in seg


def test_locomotion_upstream_invalid_segment_blank(tmp_path):
    stem = "vid"
    _put_frames(tmp_path, stem, "clip_0000", 2)
    task = _loco(tmp_path)
    fake = FakeClient()
    task._client = fake
    item = {"video_path": f"/x/{stem}.mp4", "video_id": stem,
            "segments": [_seg("clip_0000", 0, 39), _seg("clip_0001", 40, 79, is_valid=False)]}
    task.process_once(item)
    data = json.loads((tmp_path / "output" / f"{stem}.json").read_text())
    segs = data["caption_locomotion"]["segments"]
    assert segs[1]["comprehensive_narrative"] == "" and segs[1]["comprehensive_narrative_zh"] == ""
    assert data["segments"][1]["is_valid"] is False
    assert fake.caption_calls == 2


def test_locomotion_missing_frames_marks_invalid(tmp_path):
    stem = "vid"  # no frames written
    task = _loco(tmp_path)
    task._client = FakeClient()
    item = {"video_path": f"/x/{stem}.mp4", "video_id": stem, "segments": [_seg("clip_0000", 0, 39)]}
    task.process_once(item)
    data = json.loads((tmp_path / "output" / f"{stem}.json").read_text())
    assert data["segments"][0]["is_valid"] is False
    assert data["caption_locomotion"]["segments"][0]["comprehensive_narrative"] == ""
    info = json.loads((tmp_path / "log" / "info" / f"{stem}.json").read_text())
    assert info["annotation_info"]["caption_locomotion"]["is_valid"] is False


def test_locomotion_missing_video_path(tmp_path):
    task = _loco(tmp_path)
    task._client = FakeClient()
    assert task.process_once({"id": 7, "video_id": "vid7", "segments": [_seg("c", 0, 1)]}) is None
    info = json.loads((tmp_path / "log" / "info" / "vid7.json").read_text())
    assert info["annotation_info"]["caption_locomotion"]["is_valid"] is False


def test_locomotion_reruns_only_failed_segment(tmp_path):
    stem = "vid"
    _put_frames(tmp_path, stem, "clip_0000", 3)
    _put_frames(tmp_path, stem, "clip_0001", 3)
    info_dir = tmp_path / "log" / "info"; info_dir.mkdir(parents=True)
    (info_dir / f"{stem}.json").write_text(json.dumps({"annotation_info": {
        "caption_locomotion": {
            "type": "locomotion", "is_valid": False, "invalid_reason": "segment(s) failed",
            "segments": [
                {"segment_id": "clip_0000", "is_valid": True, "invalid_reason": ""},
                {"segment_id": "clip_0001", "is_valid": False, "invalid_reason": "empty caption"}]}}}))
    out_dir = tmp_path / "output"; out_dir.mkdir(parents=True)
    delivery = {
        "video_path": f"/x/{stem}.mp4", "video_id": stem,
        "segments": [_seg("clip_0000", 0, 39), _seg("clip_0001", 40, 79, is_valid=False)],
        "caption_locomotion": {"task_text": "", "task_text_zh": "", "segments": [
            {"segment_id": "clip_0000", "start_idx": 0, "end_idx": 39,
             "comprehensive_narrative": "OLD0", "comprehensive_narrative_zh": "旧0",
             "scene_static": "OLDS", "scene_static_zh": "旧S"},
            {"segment_id": "clip_0001", "start_idx": 40, "end_idx": 79,
             "comprehensive_narrative": "", "comprehensive_narrative_zh": "",
             "scene_static": "", "scene_static_zh": ""}]}}
    (out_dir / f"{stem}.json").write_text(json.dumps(delivery))

    task = _loco(tmp_path)
    fake = FakeClient()
    task._client = fake
    task.process_once(dict(delivery))  # loader would pass the enriched item

    data = json.loads((out_dir / f"{stem}.json").read_text())
    segs = data["caption_locomotion"]["segments"]
    assert segs[0]["comprehensive_narrative"] == "OLD0"          # reused, verbatim
    assert segs[1]["comprehensive_narrative"].startswith("EN caption")  # recaptioned
    assert fake.caption_calls == 2                               # only clip_0001's 2 fields
    assert data["segments"][1]["is_valid"] is True
    info = json.loads((tmp_path / "log" / "info" / f"{stem}.json").read_text())
    caption = info["annotation_info"]["caption_locomotion"]
    assert caption["is_valid"] is True                          # rollup converged
    assert {s["segment_id"]: s["is_valid"] for s in caption["segments"]} == {
        "clip_0000": True, "clip_0001": True}


# ---------------------------------------------------------------------------
# Manipulation (segment-level)
# ---------------------------------------------------------------------------

def test_manipulation_multi_segment(tmp_path):
    stem = "vid"
    for sid in ["clip_0000", "clip_0001", "clip_0002"]:
        _put_frames(tmp_path, stem, sid, 3)
    task = _manip(tmp_path)
    fake = FakeClient()
    task._client = fake
    item = {"video_path": f"/x/{stem}.mp4", "video_id": stem,
            "segments": [_seg("clip_0000", 0, 39), _seg("clip_0001", 40, 79), _seg("clip_0002", 80, 119)]}
    assert task.process_once(item) is item
    sec = json.loads((tmp_path / "output" / f"{stem}.json").read_text())["caption_manipulation"]
    assert sec["task_text"].startswith("EN caption")
    spans = [(s["start_idx"], s["end_idx"]) for s in sec["segments"]]
    assert spans == [(0, 39), (40, 79), (80, 119)]
    assert all(s["subtask_text"].startswith("EN caption") for s in sec["segments"])
    assert fake.caption_calls == 4


def test_manipulation_single_segment_no_overview(tmp_path):
    stem = "vid"
    _put_frames(tmp_path, stem, "clip_0000", 3)
    task = _manip(tmp_path)
    fake = FakeClient()
    task._client = fake
    item = {"video_path": f"/x/{stem}.mp4", "video_id": stem, "segments": [_seg("clip_0000", 0, 29)]}
    task.process_once(item)
    sec = json.loads((tmp_path / "output" / f"{stem}.json").read_text())["caption_manipulation"]
    assert sec["task_text"] == ""
    assert len(sec["segments"]) == 1
    assert fake.caption_calls == 1


def test_manipulation_multi_field(tmp_path):
    stem = "vid"
    for sid in ["clip_0000", "clip_0001"]:
        _put_frames(tmp_path, stem, sid, 2)
    task = _manip(
        tmp_path,
        prompt_fields=dict(task=["task_text"],
                           subtask=["subtask_text", dict(name="subtask_fine", variant="subtask_text")]),
    )
    task._client = FakeClient()
    item = {"video_path": f"/x/{stem}.mp4", "video_id": stem,
            "segments": [_seg("clip_0000", 0, 39), _seg("clip_0001", 40, 79)]}
    task.process_once(item)
    seg = json.loads((tmp_path / "output" / f"{stem}.json").read_text())["caption_manipulation"]["segments"][0]
    assert "subtask_text" in seg and "subtask_fine" in seg
    assert "subtask_text_zh" in seg and "subtask_fine_zh" in seg


def test_manipulation_upstream_invalid_blank(tmp_path):
    stem = "vid"
    _put_frames(tmp_path, stem, "clip_0000", 2)
    task = _manip(tmp_path)
    task._client = FakeClient()
    item = {"video_path": f"/x/{stem}.mp4", "video_id": stem,
            "segments": [_seg("clip_0000", 0, 39), _seg("clip_0001", 40, 79, is_valid=False)]}
    task.process_once(item)
    sec = json.loads((tmp_path / "output" / f"{stem}.json").read_text())["caption_manipulation"]
    assert sec["segments"][1]["subtask_text"] == ""
    assert sec["task_text"] == ""


# ---------------------------------------------------------------------------
# Config validation (construction-time errors)
# ---------------------------------------------------------------------------

def test_prompt_fields_required(tmp_path):
    with pytest.raises(ValueError):
        LocomotionCaptionTask(input_path=DEFAULT_INPUT_PATH, output_path=tmp_path,
                              runtime=_RUNTIME, vlm=dict(type="local", model="fake"),
                              camera_pose=dict(use_trajectory_hint=False))


def test_empty_prompt_variant_rejected(tmp_path):
    with pytest.raises(ValueError):
        _loco(tmp_path, prompt_fields=dict(task=[], subtask=["dense_temporal"]))


def test_duplicate_field_names_rejected(tmp_path):
    with pytest.raises(ValueError):
        _manip(tmp_path, prompt_fields=dict(task=["task_text"],
                                            subtask=["subtask_text", dict(name="subtask_text")]))


def test_camera_fields_required_when_hint_on(tmp_path):
    with pytest.raises(ValueError):
        LocomotionCaptionTask(input_path=DEFAULT_INPUT_PATH, output_path=tmp_path,
                              runtime=_RUNTIME, vlm=dict(type="local", model="fake"),
                              prompt_fields=dict(task=[], subtask=["comprehensive_narrative"]),
                              camera_pose=dict(use_trajectory_hint=True))  # no fields


def test_vlm_type_model_required(tmp_path):
    with pytest.raises(ValueError):
        LocomotionCaptionTask(input_path=DEFAULT_INPUT_PATH, output_path=tmp_path,
                              runtime=_RUNTIME, vlm=dict(type="local"),  # no model
                              prompt_fields=dict(task=[], subtask=["comprehensive_narrative"]),
                              camera_pose=dict(use_trajectory_hint=False))

"""Order regression using CPU media and explicit model doubles, not GPU evidence."""
import copy
import json

import numpy as np
import pytest

from video2data.common.storage.local import atomic_json, read_json, sha256
from . import media, models
from .server import curation_stage_labels
from .test_curation import config
from .workflow import STAGES, Workflow, load_publication, trace, verify


def test_preprocessing_does_not_export_segments(config, tmp_path):
    src = config["inputs"][0]
    qc = media.quality(src, tmp_path/"qc", config["parameters"])
    plan = media.prepare_analysis(src, qc, tmp_path/"analysis", config["parameters"])
    assert len(plan["windows"]) == 3 and not plan["materialized_clips"]
    assert all("segment_id" not in w and "media" not in w for w in plan["windows"])
    assert not list((tmp_path/"analysis").rglob("*.mp4"))
    assert [w["start_frame"] for w in plan["windows"]] == [0,10,20]


def test_no_clip_until_annotation_attempt_then_resume(config):
    worker = Workflow(config)
    worker.execute(stop_after="semantic_gate")
    assert not (worker.run/"stages/segments.json").exists()
    assert not list((worker.run/"artifacts").glob("*/segments/*/*.mp4"))
    before = read_json(worker.run/"checkpoint/test_video/quality.json")
    report = Workflow(config,worker.id).execute()
    assert report["execution_order"] == list(STAGES)
    assert report["order_validation"] == "align_annotate_segment_v2_passed"
    assert report["cpu_processing_passed"] and not report["full_plan_complete"]
    assert read_json(worker.run/"checkpoint/test_video/quality.json") == before
    _,_,rows = load_publication(worker.root,worker.id)
    assert len(rows[0]["segments"]["segments"]) == 3
    assert rows[0]["segments"]["annotation_status"] == "blocked"
    assert rows[0]["qwen"]["model_called"] is False
    for frame in (0,11,22):
        result=trace(worker.root,worker.id,"test_video",frame)
        assert result["segment"]["analysis_window_id"] == result["analysis_window"]["window_id"]


def test_lineage_chain_encodes_alignment_annotation_before_segments(config):
    worker=Workflow(config);worker.execute()
    history=read_json(worker.run/"stage_history.json")
    keys=[h["stage"] for h in history]
    assert keys.index("source_pose") < keys.index("vipe") < keys.index("qwen") < keys.index("semantic_gate") < keys.index("segments")
    assert all(b["input_dataset"]==a["output_dataset"] for a,b in zip(history,history[1:]))
    events=[read_json(p) for p in (worker.run/"outbox/pending").glob("*.json")]
    assert not [e for e in events if e["job"]["name"] in {"video_curation.qwen","video_curation.vipe"}]
    assert any(e["job"]["name"]=="video_curation.segments" for e in events)
    history[3],history[-2]=history[-2],history[3]
    atomic_json(worker.run/"stage_history.json",history)
    with pytest.raises(ValueError,match="stage_order"):
        verify(worker.root,worker.id)


def test_new_segment_carries_annotation_reference_not_copied_truth(config,tmp_path):
    src=config["inputs"][0];qc=media.quality(src,tmp_path/"qc",config["parameters"])
    analysis=media.prepare_analysis(src,qc,tmp_path/"analysis",config["parameters"])
    annotations=dict(execution="succeeded",results=[dict(analysis_window_id=w["window_id"],execution="succeeded",
        evidence=[{"source_frame_index":w["start_frame"]}],screening={"effective_decision":"uncertain"}) for w in analysis["windows"]])
    before=copy.deepcopy(annotations)
    result=media.segmentation(src,qc,tmp_path/"segments",config["parameters"],analysis,annotations,{"execution":"failed"})
    assert annotations==before
    for seg in result["segments"]:
        ref=seg["annotation_references"][0]
        assert ref["analysis_window_id"]==seg["analysis_window_id"]
        assert ref["evidence_frames"]==[seg["start_frame"]]
        assert seg["pose_status"]=="failed" and not seg["training_eligible"]


def test_segment_pose_status_uses_matching_window(config,tmp_path):
    src=config["inputs"][0];qc=media.quality(src,tmp_path/"qc",config["parameters"])
    analysis=media.prepare_analysis(src,qc,tmp_path/"analysis",config["parameters"])
    windows=[w["window_id"] for w in analysis["windows"]]
    annotations={"execution":"not_executed","results":[]}
    pose={"execution":"failed","shots":[
        {"analysis_window_id":windows[0],"execution":"succeeded"},
        {"analysis_window_id":windows[1],"execution":"failed"}]}
    result=media.segmentation(src,qc,tmp_path/"segments",config["parameters"],analysis,annotations,pose)
    statuses={seg["analysis_window_id"]:seg["pose_status"] for seg in result["segments"]}
    assert statuses=={windows[0]:"succeeded",windows[1]:"failed",windows[2]:"not_executed"}
    legacy=media.segmentation(src,qc,tmp_path/"legacy",config["parameters"],analysis,
                              annotations,{"execution":"failed"})
    assert {seg["pose_status"] for seg in legacy["segments"]}=={"failed"}


def test_single_frame_windows_are_not_materialized(config,tmp_path,monkeypatch):
    import video2data.tasks.segmentation.fixed_clip as fixed_clip
    src=config["inputs"][0];qc=media.quality(src,tmp_path/"qc",config["parameters"])
    analysis={"execution":"succeeded",
              "windows":[{"window_id":"window_short","start_frame":0,"end_frame_exclusive":1,"shot_start":0},
                         {"window_id":"window_ok","start_frame":1,"end_frame_exclusive":3,"shot_start":1}],
              "scene_candidates":[],"boundary_policy":"test","detector":"test"}
    calls=[]
    def fake_extract(path,output,start,end):
        calls.append((start,end));return [0.0]*(end-start)
    monkeypatch.setattr(fixed_clip,"extract_clip",fake_extract)
    result=media.segmentation(src,qc,tmp_path/"segments",config["parameters"],analysis,
                              {"execution":"not_executed","results":[]},{"execution":"failed"})
    assert calls==[(1,3)]
    assert [seg["analysis_window_id"] for seg in result["segments"]]==["window_ok"]
    assert result["skipped_ranges"]==[{"analysis_window_id":"window_short",
        "start_frame":0,"end_frame_exclusive":1,"reason":"too_short"}]


def test_video_with_only_one_frame_is_not_materialized(config,tmp_path,monkeypatch):
    import video2data.tasks.segmentation.fixed_clip as fixed_clip
    src=config["inputs"][0];qc=media.quality(src,tmp_path/"qc",config["parameters"])
    analysis={"execution":"succeeded",
              "windows":[{"window_id":"window_only","start_frame":0,"end_frame_exclusive":1,"shot_start":0}],
              "scene_candidates":[],"boundary_policy":"test","detector":"test"}
    calls=[]
    monkeypatch.setattr(fixed_clip,"extract_clip",lambda *args:calls.append(args))
    result=media.segmentation(src,qc,tmp_path/"segments",config["parameters"],analysis,
                              {"execution":"not_executed","results":[]},{"execution":"failed"})
    assert calls==[] and result["segments"]==[]
    assert result["skipped_ranges"]==[{"analysis_window_id":"window_only",
        "start_frame":0,"end_frame_exclusive":1,"reason":"too_short"}]


def test_vipe_temporary_input_removed_and_source_indices_restored(config,tmp_path,monkeypatch):
    src=config["inputs"][0];qc=media.quality(src,tmp_path/"qc",config["parameters"])
    analysis=media.prepare_analysis(src,qc,tmp_path/"analysis",config["parameters"])
    config["gpu_enabled"]=True
    lock=tmp_path/"lock.json";atomic_json(lock,{"synthetic_test_only":True})
    config["vipe"]=dict(commit="test-double",weights_manifest=str(lock),executable="model-double")
    monkeypatch.setattr('video2data.deploy.models.gpu_runtime.verify_weights',lambda p:"test-only")
    original=models.subprocess.Popen
    called=[]
    def process(command,*args,**kwargs):
        if command[0]!="model-double":return original(command,*args,**kwargs)
        from pathlib import Path
        video=Path(command[2]);out=Path(command[-1]);called.append(video)
        n=len(media.probe(video)[1]);indices=np.arange(n)
        (out/"pose").mkdir();(out/"intrinsics").mkdir()
        np.savez(out/"pose"/(video.stem+".npz"),inds=indices,data=np.tile(np.eye(4),(n,1,1)))
        np.savez(out/"intrinsics"/(video.stem+".npz"),inds=indices,data=np.ones((n,4)))
        class Done:
            returncode=0
            def wait(self,**kw):return 0
        return Done()
    monkeypatch.setattr(models.subprocess,"Popen",process)
    folder=tmp_path/"run/artifacts/test/vipe/attempt";folder.mkdir(parents=True)
    result=models.vipe_pose(src,analysis,qc,tmp_path/"analysis",folder,config)
    assert result["execution"]=="succeeded" and len(called)==3
    assert all(not p.exists() for p in called)
    assert [r["source_frame_index"] for s in result["shots"] for r in s["rows"]]==list(range(23))
    assert all("analysis_window_id" in s and "segment_id" not in s for s in result["shots"])


def test_historical_stage_order_and_labels_not_rewritten():
    keys=["register","quality","duplicates","segments","source_pose","vipe","qwen","semantic_gate","publish"]
    labels=curation_stage_labels([{"stage":k} for k in keys],[{}])
    assert list(labels)==keys and "历史批次" in labels["segments"][0]
    assert "analysis" not in labels
    newer=curation_stage_labels([{"stage":k} for k in STAGES],[{"analysis":{}}])
    assert list(newer)==list(STAGES) and newer["segments"][0]=="标注后切分"


def test_qwen_reads_source_frames_before_any_formal_clip(config,tmp_path,monkeypatch):
    from video2data.tasks.annotation.vlm_caption.vlm_client import VLMClient
    src=config["inputs"][0];src["instruction"]="向前移动"
    qc=media.quality(src,tmp_path/"qc",config["parameters"])
    analysis=media.prepare_analysis(src,qc,tmp_path/"analysis",config["parameters"])
    config["gpu_enabled"]=True
    config["qwen"].update(revision="test-only",weights_manifest="test-only")
    monkeypatch.setattr('video2data.deploy.models.gpu_runtime.verify_weights',lambda p:"test-only")
    calls=[]
    def respond(self,system_prompt,user_text,frame_paths=None,**kwargs):
        evidence=[e["source_frame_index"] for e in self.evidence]
        calls.append((self.comparison,evidence,frame_paths))
        value=(dict(decision="uncertain",reason="测试替身，不构成模型证据",evidence_frames=evidence[:1]) if self.comparison else
            dict(caption="这是用于帧映射回归的测试描述，不代表真实模型观察或业务判断。",short_caption="测试",scene="测试",objects=[],visible_actions=[],completion="未知",anomalies=[],evidence_frames=evidence[:1]))
        self.calls.append({"finish_reason":"stop","synthetic_test_only":True})
        return json.dumps(value,ensure_ascii=False)
    monkeypatch.setattr(VLMClient,"call_vlm",respond)
    folder=tmp_path/"run/artifacts/test/qwen/attempt";folder.mkdir(parents=True)
    result=models.annotate(src,qc,analysis,folder,config)
    assert result["execution"]=="succeeded" and len(calls)==6
    for record,window in zip(result["results"],analysis["windows"]):
        assert record["analysis_window_id"]==window["window_id"] and "segment_id" not in record
        assert all(window["start_frame"]<=e["source_frame_index"]<window["end_frame_exclusive"] for e in record["evidence"])
    assert not list(folder.rglob("*.mp4")) and not list(tmp_path.glob("segments/**/segment_*.mp4"))

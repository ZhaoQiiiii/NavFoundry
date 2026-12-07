"""验收器应从视频和原回复发现损坏，而不是照抄成功标记。"""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from video2data.common.storage.local import atomic_json, sha256
from video2data.tasks.evaluation.dataset_statistics.local_execution_audit import audit


def fixture(root):
    video=root/'source.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),24,(64,64))
    assert writer.isOpened()
    for n in range(3):writer.write(np.full((64,64,3),n*40,np.uint8))
    writer.release()
    probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_frames',
        '-show_entries','frame=best_effort_timestamp_time','-of','json',str(video)],
        capture_output=True,text=True,check=True)
    pts=[float(x['best_effort_timestamp_time']) for x in json.loads(probe.stdout)['frames']]
    frames=[];cap=cv2.VideoCapture(str(video))
    for i in range(3):
        ok,im=cap.read();assert ok
        ok,encoded=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,95]);assert ok
        p=root/f'{i}.jpg';p.write_bytes(encoded.tobytes());frames.append(dict(sha256=sha256(p)))
    cap.release()
    atomic_json(root/'input.json',dict(rows=[dict(sample_id='sample',cohort='development',
        pts=pts,source=dict(path=str(video),sha256=sha256(video)))],settings=dict(model=dict(model='test'))))
    atomic_json(root/'samples/sample/evidence.json',dict(decoded=dict(frames=frames)))
    return video


def test_independent_audit_redecodes_and_refuses_source_change(tmp_path):
    video=fixture(tmp_path)
    initial=audit(tmp_path)
    assert initial['redecoded_frames']==3
    assert not initial['passed']  # 没有模型原回答，不能被空成功标志放行。
    assert any('task_set_incomplete' in x for x in initial['failures'])
    video.write_bytes(video.read_bytes()+b'changed')
    result=audit(tmp_path)
    assert result['redecoded_frames']==0
    assert 'sample:source_hash_changed' in result['failures']


def test_independent_audit_checks_saved_response_hash(tmp_path):
    fixture(tmp_path);call=tmp_path/'samples/sample/A/same_frames_presence';a=call/'attempt_001'
    atomic_json(a/'request.json',dict(evidence=[dict(frame=0)],crops=[],human_labels_in_request=False))
    atomic_json(a/'response.json',dict(model='test',system_fingerprint='fixture'))
    atomic_json(call/'latest.json',dict(result=dict(execution='succeeded'),artifacts=[
        dict(path=str(p.relative_to(call)),sha256=sha256(p)) for p in sorted(a.glob('*.json'))]))
    atomic_json(a/'response.json',dict(model='different',system_fingerprint='fixture'))
    result=audit(tmp_path)
    assert any('artifact_mismatch' in x for x in result['failures'])
    assert any('served_model_mismatch' in x for x in result['failures'])
    assert not result['passed']

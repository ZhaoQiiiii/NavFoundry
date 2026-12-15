import json
import pytest
from video2data.tasks.annotation.vlm_caption import parse_annotation, annotation_schema
from video2data.tasks.conversion.dataset_export.media_bundle import export_bundles
from video2data.common.storage.local import read_json


def observation():
    return dict(caption='画面中是一条空旷走廊，镜头缓慢向前移动。远处的门逐渐靠近，画面结束时仍未进入门内。',
        short_caption='走廊前进',scene='室内',objects=['门'],visible_actions=['向前移动'],completion='尚未进门',anomalies=[],evidence_frames=[0,10])


def test_new_inference_requires_real_one_paragraph_caption():
    import jsonschema
    good=observation();jsonschema.validate(good,annotation_schema([0,10]))
    assert parse_annotation(json.dumps(good),[0,10],require_caption=True)['caption']==good['caption']
    for bad in [dict(good,caption='向前'),dict(good,caption=good['caption']+'\n第二段。'),{k:v for k,v in good.items() if k!='caption'}]:
        with pytest.raises(ValueError):parse_annotation(json.dumps(bad),[0,10],require_caption=True)
    # Historical frozen responses remain readable but are not new full captions.
    old={k:v for k,v in good.items() if k!='caption'}
    assert 'caption' not in parse_annotation(json.dumps(old),[0,10])


def test_bundle_uses_exact_caption_and_only_matching_shot(tmp_path):
    (tmp_path/'clips').mkdir();(tmp_path/'clips/v.mp4').write_bytes(b'isolated-test-video-reference');(tmp_path/'clips/f.jsonl').write_text('{}\n')
    row=dict(sample_id='s',source={'sha256':'a'*64},human_review_status='pending',
        segments={'artifact_dir':'clips','segments':[dict(segment_id='s1',analysis_window_id='w1',start_frame=0,end_frame_exclusive=11,media='v.mp4',mapping='f.jsonl')]},
        caption={'results':[dict(analysis_window_id='w1',caption_version='v1',observation=observation(),model={'model':'test'})]},
        vipe={'backend':'vipe','shots':[dict(analysis_window_id='w1',execution='succeeded',rows=[{'source_frame_index':0,'position':[0,0,0]}]),
            dict(analysis_window_id='other',execution='succeeded',rows=[{'source_frame_index':5,'position':[99,99,99]}])]})
    index=export_bundles(tmp_path,[row],'v1');assert index[0]['trajectory_rows']==1
    assert read_json(tmp_path/'outputs/s1/caption.json')['caption']==observation()['caption']
    assert not read_json(tmp_path/'outputs/s1/trajectory.json')['interpolated']
    assert len(read_json(tmp_path/'outputs/s1/bundle.json')['files'])==4


def test_adaptive_scene_detects_nonperiodic_cut_and_keeps_evidence(tmp_path):
    import cv2
    import numpy as np
    from video2data.tasks.processing.prepare_analysis import prepare_analysis
    p=tmp_path/'cut.mp4';writer=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),10,(96,64))
    for i in range(72):
        frame=np.zeros((64,96,3),dtype=np.uint8);frame[:]=(0,0,255) if i<31 else (0,255,0);writer.write(frame)
    writer.release();folder=tmp_path/'out';folder.mkdir()
    qc=dict(readable=True,pts=[i/10 for i in range(72)],hard_boundaries=[])
    result=prepare_analysis({'path':str(p),'sha256':'b'*64},qc,folder,
        dict(scene_detector='adaptive_fade',segmentation_strategy='scene',max_seconds=10,scene_min_frames=5))
    assert any(abs(r['frame']-31)<=1 for r in result['scene_candidates'])
    assert len(result['windows'])>=2
    assert any(r['start_reason'].startswith('scene_change') for r in result['windows'])
    assert list(folder.glob('boundary_*.jpg')) and not list(folder.glob('*.mp4'))

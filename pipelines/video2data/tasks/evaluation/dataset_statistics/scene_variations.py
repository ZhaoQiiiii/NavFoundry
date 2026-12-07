"""普通场景分阶段产物的独立核验，不把Caption或生成成功当成画质通过。"""
import argparse
import json
from pathlib import Path
import cv2
from video2data.common.storage.local import read_json, atomic_json, sha256


def verify(top):
    top=Path(top).resolve()
    if (top/'profile.json').exists() and read_json(top/'profile.json').get('output_mode')=='direct_reference':
        return verify_direct(top)
    transition=read_json(top/'revision_transition.json')
    previous=top/'run'; current=Path(transition['new_root'])/'run'
    old_plan=read_json(previous/'plan.json'); new_plan=read_json(current/'plan.json') if (current/'plan.json').exists() else {'cases':[]}
    preserved=set(transition['preserved_case_ids']); selected={c['id']:(previous,c) for c in old_plan['cases'] if c['id'] in preserved}
    selected.update({c['id']:(current,c) for c in new_plan['cases']})
    expected={c['id'] for c in old_plan['cases']};errors=[];rows=[];job_ids=set();bases={}
    for cid in sorted(expected):
        try:
            root,c=selected[cid];folder=root/'cases'/cid;r=read_json(folder/'record.json')
            assert r['status']=='complete','final_not_complete'
            assert sha256(c['reference'])==r['input_sha256'],'base_clip_changed'
            assert sha256(c['conditioning_image'])==r['conditioning_image_sha256'],'condition_image_changed'
            assert sha256(c['source_before_edit'])==c['source_before_edit_sha256'],'original_image_changed'
            assert sha256(folder/'output.mp4')==r['output_sha256'],'final_video_changed'
            final=read_json(folder/'server_result.json')
            assert final['id']==r['job_id'] and final['status']=='complete','final_receipt_mismatch'
            assert final['input_assets']==[r['input_asset']],'final_input_asset_mismatch'
            assert final['parameters']==r['actual_parameters'],'final_parameter_mismatch'
            assert final['parameters']['task']=='i2av','wrong_final_task'
            for k in ['model','width','height','fps','steps','num_frames','prompt','seed']:
                assert final['parameters'][k]==c[k],'final_request_mismatch:'+k
            assert final['result']['model']=='MiniMax-H3-bf16-v11','unexpected_final_model_identity'
            base=Path(c['reference']).resolve().parent
            if str(base) not in bases:
                br=read_json(base/'record.json');bs=read_json(base/'server_result.json')
                assert br['status']=='complete' and bs['parameters']['task']=='t2av','base_generation_not_verified'
                assert br['output_sha256']==sha256(c['reference']),'base_output_changed'
                assert bs['result']['model']=='MiniMax-H3-bf16-v11','unexpected_base_model'
                bases[str(base)]=br['job_id']
            edit_folder=Path(c['image_edit']['preview']).parent
            er=read_json(edit_folder/'record.json'); raw=read_json(edit_folder/'server_result.json')
            assert er['status']=='complete' and raw['status']=='complete','edit_not_complete'
            assert raw['parameters']['task']=='ref2av','wrong_modification_task'
            assert raw['parameters']['prompt']==c['edit_prompt'],'modification_prompt_mismatch'
            assert raw['input_assets']==er['input_assets'],'modification_input_assets_mismatch'
            assert sha256(edit_folder/'output.mp4')==er['output_sha256'],'modification_video_changed'
            for item in er['input_files']:assert sha256(item['path'])==item['sha256'],'modification_reference_changed'
            for jid in [r['job_id'],er['job_id']]:
                assert jid not in job_ids,'duplicate_generation_job_id';job_ids.add(jid)
            cap=cv2.VideoCapture(str(folder/'output.mp4'));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            assert count==c['num_frames'],'wrong_final_frame_count'
            assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))==c['width'] and int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))==c['height'],'wrong_final_dimensions'
            assert abs(cap.get(cv2.CAP_PROP_FPS)-c['fps'])<0.01,'wrong_final_fps'
            for i in [0,count//2,count-1]:
                cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,frame=cap.read();assert ok,'final_frame_unreadable'
            cap.release()
            caption=read_json(folder/'caption/caption.json');cr=read_json(folder/'caption/raw_response.json');req=read_json(folder/'caption/request.json')
            assert caption['source_sha256']==req['source_sha256']==r['output_sha256'],'caption_video_mismatch'
            assert caption['model']==cr['model']=='Qwen3.8-Flash-Next','unexpected_caption_model'
            assert isinstance(caption['caption'],str) and len(caption['caption'])>=20,'missing_full_caption'
            assert all(type(i) is int and 0<=i<count for i in caption['evidence_frames']),'caption_evidence_out_of_range'
            rows.append({'case_id':cid,'root':str(root),'modification_job_id':er['job_id'],
                'generation_job_id':r['job_id'],'caption_model':caption['model'],'passed':True})
        except (KeyError,AssertionError,ValueError,OSError) as exc:
            errors.append({'case_id':cid,'reason':str(exc)})
    result={'scope':'视频、输入、实际模型回执和Caption来源核验；不是画质或训练准入通过率',
        'total':len(expected),'verified':len(rows),'all_complete':not errors and len(rows)==50,
        'all_selected_complete':not errors and len(rows)==50,'verified_base_clips':len(bases),
        'errors':errors,'rows':rows}
    atomic_json(top/'combined_verification.json',result);return result


def verify_direct(top):
    """独立重读底片与首中尾，核对参考帧确实来自底片及实际模型身份。"""
    import subprocess
    import numpy as np
    from .r2v_quality import verify as verify_files
    from video2data.tasks.annotation.vlm_caption import parse_annotation
    from video2data.tasks.annotation.vlm_caption.scene_caption import caption_video

    top=Path(top).resolve();root=top/'run';profile=read_json(top/'profile.json')
    plan=read_json(root/'plan.json');errors=[];bases=[]
    for source in profile['sources']:
        try:
            folder=top/'bases'/source['id'];record=read_json(folder/'record.json');raw=read_json(folder/'server_result.json')
            assert record['status']==raw['status']=='complete','base_not_complete'
            assert raw['parameters']['task']=='t2av','base_is_not_new_text_generation'
            assert raw['parameters']['prompt']==source['prompt'],'base_prompt_mismatch'
            assert raw['result']['model']=='MiniMax-H3-bf16-v11','base_model_identity_mismatch'
            assert sha256(folder/'output.mp4')==record['output_sha256'],'base_video_changed'
            # 独立调用解码器，不用准备阶段写下的帧号自证正确。
            for name,pts in [('first.png',0),('middle.png',1.5)]:
                data=subprocess.check_output(['ffmpeg','-v','error','-ss',str(pts),'-i',str(folder/'output.mp4'),
                    '-frames:v','1','-f','image2pipe','-vcodec','png','-'])
                decoded=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
                stored=cv2.imread(str(folder/name))
                assert decoded is not None and stored is not None and np.array_equal(decoded,stored),'base_reference_frame_mismatch:'+name
            bases.append({'source_id':source['id'],'job_id':record['job_id'],'passed':True})
        except (OSError,ValueError,KeyError,AssertionError,subprocess.CalledProcessError) as exc:
            errors.append({'source_id':source['id'],'reason':str(exc)})
    standard=verify_files(root)
    errors.extend(standard['errors']);rows=[]
    for case in plan['cases']:
        cap=None
        try:
            folder=root/'cases'/case['id'];record=read_json(folder/'record.json')
            cap=cv2.VideoCapture(str(folder/'output.mp4'));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            assert count==case['num_frames'],'independent_frame_count_mismatch'
            assert abs(cap.get(cv2.CAP_PROP_FPS)-case['fps'])<0.01,'independent_fps_mismatch'
            for frame_id in [0,count//2,count-1]:
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame_id);ok,frame=cap.read();assert ok,'independent_frame_decode_failed'
            if case['generation_mode']=='ref2av':
                assert record['service_result']['model']=='MiniMax-H3-bf16-v11','generation_model_identity_mismatch'
            caption=read_json(folder/'caption/caption.json');request=read_json(folder/'caption/request.json')
            raw_caption=read_json(folder/'caption/raw_response.json')
            assert caption['model']==profile['caption']['model'],'unexpected_caption_model'
            assert all(type(i) is int and 0<=i<count for i in caption['evidence_frames']),'caption_evidence_out_of_range'
            assert {x['frame'] for x in request['evidence']}=={0,18,36,54,72},'caption_evidence_coverage_mismatch'
            # 缓存复核会重新解码证据并计算完整请求摘要，禁止核验步骤发出模型请求。
            class ReadOnlyCaptionClient:
                config={'model':profile['caption']['model']}
                def post(self,*args,**kwargs):raise AssertionError('verifier_must_not_call_a_model')
            caption_video(folder/'output.mp4',folder/'caption',ReadOnlyCaptionClient(),purpose='game_art')
            parsed=parse_annotation(raw_caption['choices'][0]['message']['content'],[0,18,36,54,72],require_caption=True)
            for key,value in parsed.items():
                assert caption.get(key)==value,'caption_does_not_match_raw_response:'+key
            rows.append({'case_id':case['id'],'mode':case['generation_mode'],'passed':True})
        except (OSError,ValueError,KeyError,AssertionError) as exc:
            errors.append({'case_id':case['id'],'reason':str(exc)})
        finally:
            if cap is not None:cap.release()
    if (root/'generation_manifest.json').exists():
        for item in read_json(root/'generation_manifest.json')['inputs']:
            for sidecar in item.get('sidecars',[]):
                if sha256(sidecar['path'])!=sidecar['sha256']:
                    errors.append({'case_id':item['sample_id'],'reason':'frozen_sidecar_changed:'+sidecar['role']})
    result={'scope':'游戏美术文件、底片原帧、真实生成收据与Caption验收；不是画面效果通过率',
        'total':len(plan['cases']),'verified':len(rows),'verified_base_clips':len(bases),
        'all_complete':not errors and len(rows)==len(plan['cases'])==50,
        'all_selected_complete':not errors and len(rows)==len(plan['cases']),
        'generated_variants':sum(c['generation_mode']=='ref2av' for c in plan['cases']),
        'processed_variants':sum(c['generation_mode']=='postprocess' for c in plan['cases']),
        'bases':bases,'rows':rows,'errors':errors}
    atomic_json(top/'combined_verification.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);a=p.parse_args()
    result=verify(a.root);print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False,indent=2))
    if not result['all_complete']:raise SystemExit(1)

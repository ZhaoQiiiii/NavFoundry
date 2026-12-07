"""由普通美术素材与变化配置准备计划；复用既有生成、后处理、质检和发布器。"""
import argparse
import math
import re
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "pipelines"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from video2data.common.storage.local import atomic_json, read_json, sha256
from video2data.configs.sections import load_task_settings
from video2data.workflows.generated_video_to_review.r2v_quality import probe, index
from video2data.workflows.generated_video_to_review.scene_variations import extract_frame
from video2data.web.backend.r2v_quality import publish


def prepare(config_path, service_profile, root, public, preset=None):
    config_path=Path(config_path).resolve(); spec=load_task_settings(config_path,'asset_variations',preset)
    root=Path(root).resolve(); root.mkdir(parents=True,exist_ok=True)
    frozen=root/'variation_config.json'
    if frozen.exists() and read_json(frozen)!=spec: raise ValueError('variation_config_changed_use_new_batch')
    prior=read_json(service_profile)
    generation={**prior['generation'],**spec.get('generation',{})}
    if generation['model']!='minimax-h3-pro5000-1-dynamic': raise ValueError('this_profile_requires_pro5000')
    cases=[];seen=set();labels={'material':'外观','background':'背景','lighting':'天气与光照','imaging':'成像效果'}
    for source in spec['sources']:
        sid=source['id']
        if not re.fullmatch(r'[a-zA-Z0-9_-]+',sid) or sid in seen: raise ValueError('invalid_or_duplicate_source_id')
        seen.add(sid); video=(config_path.parent/source['path']).resolve(); source_hash=sha256(video)
        if source.get('sha256') and source['sha256']!=source_hash: raise ValueError('source_hash_mismatch')
        facts=probe(video); stream=next(s for s in facts['streams'] if s['codec_type']=='video')
        numerator,denominator=map(int,stream['r_frame_rate'].split('/'));fps=numerator/denominator
        count=int(stream['nb_read_frames']);last=(count-1)/fps
        if count<2: raise ValueError('source_needs_two_distinct_frames')
        # 参考时刻可由素材配置指定，避免默认前两秒恰好没有主体。
        # 这些仍是独立参考图片，不代表服务获得了整段视频或动作约束。
        times=source.get('reference_times_s',[0,min(1.5,last)])
        if (not isinstance(times,list) or not 2<=len(times)<=9 or
            any(type(t) not in (int,float) or not math.isfinite(t) or t<0 or t>last for t in times) or
            len({round(t*fps) for t in times})!=len(times)):
            raise ValueError('reference_times_need_2_to_9_distinct_valid_frames')
        images=[]
        for number,at in enumerate(times):
            target=root/'references'/sid/f'{number}.png';target.parent.mkdir(parents=True,exist_ok=True)
            extract_frame(video,target,at);images.append(str(target))
        for category in labels:
            for change in spec.get(category,[]):
                if not re.fullmatch(r'[a-zA-Z0-9_-]+',change['id']):raise ValueError('invalid_change_id')
                local=category=='imaging'
                prompt=(f"Create a coherent visual-art video using the reference images of {source['description']}. "
                    f"Preserve: {source['preserve']}. Requested change: {change.get('text',change['label'])}. "
                    "Change only the requested aspect. Keep all other visible features as close to the references as possible. "
                    "The change should be present from first to last frame. "
                    +spec.get('motion_instruction','Use a fixed camera and only subtle natural motion. ')+
                    ' No text, logos or interface overlays. One continuous shot.')
                case={**generation,'id':sid+'_'+category+'_'+change['id'],'source_id':sid,'source_label':source['label'],
                    'reference':str(video),'reference_images':[] if local else images,'reference_frame_times':times,
                    'source_record':{'path':str(video),'source_sha256':source_hash,'reference_sha256':source_hash,
                        'note':source.get('note','用户选定的普通美术参考片；生成结果不继承源动作或训练标签。')},
                    'category':category,'category_label':labels[category],'repeat_of':None,
                    'generation_mode':'postprocess' if local else 'ref2av','prompt':prompt,'prompt_zh':change['label'],
                    'preserve':source.get('preserve_zh',source['preserve']),'change':change['label'],
                    'seed':generation['seed']+len(cases)}
                if local:
                    case.update(effect=change['id'],width=stream['width'],height=stream['height'],fps=fps,num_frames=count)
                cases.append(case)
    ids=[c['id'] for c in cases]
    if not ids or len(set(ids))!=len(ids):raise ValueError('empty_or_duplicate_cases')
    plan={'root':str(root),'service':prior['service'],'cases':cases,'purpose':'game_art_visual_review',
        'output_mode':'direct_reference','require_caption':False,'namespace':root.parent.name,
        'title':spec.get('title','素材变化 · 自动工作流'),'public_purpose':'普通美术素材变化；不包含目标框、轨迹或识别训练标签。',
        'poll_seconds':2,'max_job_wait_seconds':2400,'limits':f"{len(seen)}份参考素材，{len(cases)}个变化版本；不是独立动作数量。",
        'model_note':'Pro5000 MiniMax-H3 ref2av生成；成像变化走FFmpeg。调用成功不代表主体保持通过。',
        'comparison_note':'原视频、参考帧、变化要求、生成视频及实测耗时逐条对应。生成会重画动作；本地后处理保留原有动作。'}
    path=root/'plan.json'
    if path.exists() and read_json(path)!=plan:raise ValueError('frozen_plan_changed_use_new_batch')
    atomic_json(frozen,spec);atomic_json(path,plan);index(root,plan);publish(root,public)
    return path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['config','service-profile','root','public']:p.add_argument('--'+name,required=True)
    p.add_argument('--preset')
    a=p.parse_args();print(prepare(a.config,a.service_profile,a.root,a.public,a.preset))

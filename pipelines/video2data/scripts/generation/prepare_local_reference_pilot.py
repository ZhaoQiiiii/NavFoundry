"""只准备本地参考片的六条画面质量试跑；不生成、不覆盖历史批次。

原始长 Prompt 保留供对照。只提取环境段用于本次视觉效果试验，
不继承原视频的动作、轨迹、目标框或训练标签。
"""
import argparse
import json
import shutil
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "pipelines"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from video2data.common.storage.local import atomic_json, read_json, sha256
from video2data.workflows.generated_video_to_review.scene_variations import extract_frame
from video2data.workflows.generated_video_to_review.r2v_quality import index
from video2data.web.backend.r2v_quality import publish


def environment_only(text):
    # 原文后面的目标尺寸、背景切换次数和轨迹要求不作为本轮生成条件。
    first = text.split('\n\n')[0]
    start = first.index('Show ')
    end = first.index('The sky also contains')
    return first[start:end].strip()


def prepare(prompts, sources_path, service_profile, root, public):
    root=Path(root).resolve(); public=Path(public).resolve()
    root.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(l) for l in Path(prompts).read_text().splitlines() if l.strip()]
    if len({r['id'] for r in rows})!=len(rows): raise ValueError('duplicate_prompt_id')
    catalog={r['id']:r for r in rows}
    sources=read_json(sources_path)
    prior=read_json(service_profile)
    pairs=[('001_suburban_treeline_water_tower_dense_fog_diffuse','城郊晨雾'),
           ('141_coastal_harbor_water_tower_clear_hard_side','海岸晴天侧光'),
           ('200_mountain_reservoir_parking_complex_broken_clouds','山地水库与云层')]
    cases=[]
    adaptation='只采用原文的场景、天气、光照段。主体沿用参考图中的小飞机；未使用四旋翼结构、目标尺寸、指定航线、背景切换次数及鸟/气球要求。动作重新生成；本轮只评价画面质量。'
    for source in sources:
        video=Path(source['path']).resolve()
        if sha256(video)!=source['sha256']: raise ValueError('reference_video_changed')
        folder=root/'references'/source['id']; folder.mkdir(parents=True,exist_ok=True)
        images=[]
        for t in [3.5,4.5]:
            dest=folder/f'frame_{t:.1f}s.png'
            extract_frame(video,dest,t); images.append(str(dest))
        for n,(pid,label) in enumerate(pairs):
            original=catalog[pid]['prompt']; env=environment_only(original)
            prompt=('Create a 15-second continuous visual-effects shot using the two images as references '
                    'to the same small rigid model aeroplane. Preserve its visible solid fuselage, fixed wings '
                    'and tail as an inanimate model aircraft. Keep a simple white painted surface with natural shading. '
                    'Use the reference images for the subject appearance, not their plain background. '
                    +env+' Allow a gentle continuous natural movement through the new scenery. '
                    'Use a fixed camera, coherent rigid geometry and consistent weather throughout. '
                    'The requested environment must be present from the first frame. '
                    'No scene cuts, interface graphics or text. This is a visual-effects quality sample.')
            cases.append({'id':source['id']+'__'+pid,'source_id':source['id'],'source_label':source['label'],
                'reference':str(video),'reference_images':images,'reference_frame_times':[3.5,4.5],
                'source_record':{'path':str(video),'archive':source['archive'],'member':source['member'],
                    'reference_sha256':source['sha256'],'source_sha256':source['sha256'],
                    'note':'用户提供的原始参考片；只送两张外观参考帧，不传原视频运动。'},
                'category':['fog','sunny','cloudy'][n],'category_label':label,'repeat_of':None,
                'generation_mode':'ref2av','original_prompt':original,'reference_prompt_id':pid,
                'prompt_adaptation':adaptation,'prompt':prompt,'prompt_zh':label+'，保留白色模型飞机外观，动作重新生成',
                'preserve':'参考飞机的外观和刚性结构；不要求复制原动作','change':label,
                'model':'minimax-h3-pro5000-1-dynamic','num_frames':361,'width':768,'height':432,
                'fps':24,'steps':4,'seed':2026110600+n})
    plan={'root':str(root),'service':prior['service'],'cases':cases,'poll_seconds':2,
          'max_job_wait_seconds':2400,'purpose':'ordinary_visual_quality','output_mode':'direct_reference',
          'title':'本地白模与蓝天版 · Pro5000 六条试跑',
          'public_purpose':'用户本地参考片的生成画面质量试验；没有目标框、轨迹或识别训练标签。',
          'limits':'同一回合的灰底与蓝天版各3条，共6个结果，不是6段独立动作。原片约6.6秒，生成请求约15秒，时间点不代表同一动作。',
          'model_note':'明确选择 Pro5000 MiniMax-H3 多参考图 ref2av；不使用 2K Regenerate。',
          'comparison_note':adaptation,'require_caption':False}
    path=root/'plan.json'
    if path.exists() and read_json(path)!=plan: raise ValueError('existing_pilot_plan_changed')
    frozen=root/'prompts.original.jsonl'
    if frozen.exists() and sha256(frozen)!=sha256(prompts): raise ValueError('prompt_source_changed')
    if not frozen.exists(): shutil.copy2(prompts,frozen)
    atomic_json(path,plan);index(root,plan);publish(root,public)
    return path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['prompts','sources','service-profile','root','public']: p.add_argument('--'+name,required=True)
    a=p.parse_args();print(prepare(a.prompts,a.sources,a.service_profile,a.root,a.public))

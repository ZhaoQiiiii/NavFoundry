"""准备独立游戏美术批次；只写计划，不调用模型。

服务地址与证书复用本机已验证的 service profile；凭据不复制。
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "pipelines"))

from video2data.common.storage.local import atomic_json, read_json
from video2data.configs.sections import load_task_settings


def prepare(service_profile, root, public_output, config_path=None):
    repo=Path(__file__).resolve().parents[4]
    preset=load_task_settings(config_path or repo/'pipelines/video2data/configs/base.yaml','game_art_variations')
    prior=read_json(service_profile);root=Path(root).resolve()
    subject=preset['subject']
    sources=[]
    for item in preset['sources']:
        sources.append({**item,'prompt':f"A three-second game-art product showcase: {subject}. "
            f"Visual style: {item['style']}. The full aircraft has a continuous solid fuselage, two symmetric main wings, "
            "a stable tail and fixed landing gear. A slow subtle display-stand rotation gives a small change of viewing angle. "
            "Fixed camera, coherent geometry and stable exposure. Clean composition with no text or interface overlays.",
            'note':'本批由MiniMax新建的虚构民用飞机模型展示素材；用于游戏美术画面对照。'})
    variations=[]
    categories={'material':'外观变化','background':'背景变化','lighting':'天气与光照','imaging':'成像变化'}
    for source in sources:
        for category,label in categories.items():
            for change in preset[category]:
                number=len(variations)+1
                prompt=(f"Create one coherent game-art showcase video using these two frames as references to the SAME decorative aircraft and stand. "
                    f"Keep the source rendering style, full aircraft structure and display-stand composition recognizable. "
                    f"Requested change: {change.get('text',change['zh'])} "
                    "The requested appearance must already be present at the first frame and persist through the last frame. "
                    "A small natural display-stand rotation is permitted. Keep the full aircraft clearly visible throughout. "
                    "Keep exposure stable. Output one continuous shot with no text or interface overlays.")
                variations.append({'id':f"{number:02d}_{source['id']}_{category}_{change['id']}",
                    'source_id':source['id'],'category':category,'category_label':label,
                    'preserve':preset['preserve'],'change':change['zh'],
                    'prompt':prompt,'prompt_zh':change['zh'],
                    **({'effect':change['id']} if category=='imaging' else {})})
    for source,change,zh in [
        (sources[0],'Paint the aircraft orange and use warm dusk side-light.','橙色机身＋黄昏侧光'),
        (sources[1],'Paint the aircraft pale blue and replace the distant backdrop with a leafy garden.','浅蓝机身＋树林背景')] if len(sources)>=2 else []:
        number=len(variations)+1
        variations.append({'id':f"{number:02d}_{source['id']}_combined",'source_id':source['id'],
            'category':'combined','category_label':'组合变化','preserve':preset['preserve'],'change':zh,
            'prompt':f"Use both reference frames for the same decorative game aircraft and display stand. {change} "
                "Keep the rigid aircraft structure, source art style and full-object composition. "
                "The requested changes are present from first to last frame. One continuous product-showcase shot, stable lighting, subtle natural motion.",
            'prompt_zh':zh})
    profile={k:prior[k] for k in ['service','caption','caption_ca_file']}
    profile.update(root=str(root),public_output=str(Path(public_output).resolve()),
        output_mode='direct_reference',namespace='GameArt50_20261106',purpose='game_art_visual_review',
        title='游戏美术50条 · 原片与完整成片对照',
        generation={**prior['generation'],'seed':2026110600,'num_frames':73},sources=sources,variations=variations,
        limits='三段独立游戏模型展示底片；允许动作重生成。38条MiniMax变化、12条本地成像效果；不是50种独立动作。',
        model_note='MiniMax-H3多参考图直接生成完整视频，不再取首帧二次生成。成像变化由FFmpeg处理，Caption只观察实际成片。',
        comparison_note='原片、实际参考帧、变化要求、成片及耗时逐条保存。调用成功与美术效果通过分别统计。')
    path=root/'profile.json'
    if path.exists() and read_json(path)!=profile:raise ValueError('existing_profile_changed_create_new_root')
    atomic_json(path,profile)
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--service-profile',required=True);parser.add_argument('--root',required=True)
    parser.add_argument('--public-output',required=True);parser.add_argument('--config')
    args=parser.parse_args();print(prepare(args.service_profile,args.root,args.public_output,args.config))

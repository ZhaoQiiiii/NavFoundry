"""整理当前助手已完成的视觉记录，不调用模型，也不自动产生判断。

输入必须包含逐条 observation、看过的帧号和处置结果。程序校验原文件
SHA-256，生成互斥清单和现有反馈页的数据。AI 复看不是人工标注真值。
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from video2data.common.storage.local import atomic_json, sha256

STATUS = {'usable_candidate': 'ok', 'exclude_candidate': 'problem', 'needs_review': 'uncertain'}
REASONS = {
    'appearance_deformation': '表面痕迹逐渐变成立体物体',
    'shape_deformation': '物体部件发生形变',
    'contact_drift': '物体与地面参照发生滑移',
    'appearance_uncertain': '物体出现过程看不清',
    'geometry_uncertain': '空间或结构变化待确认',
    'motion_uncertain': '相机运动与物体运动难区分',
    'ordinary_motion': '加密查看后未确认异常',
}


def validate(manifest, reviews, expected=360):
    """缺记录、错帧或来源变化时中止，不能靠已有成功标志发布。"""
    rows = manifest['rows']
    ids = [r['sample_id'] for r in rows]
    indices = [str(r['index']) for r in rows]
    if len(rows) != expected or len(set(ids)) != expected or len(set(indices)) != expected:
        raise ValueError('population_mismatch')
    if set(reviews) != set(indices):
        raise ValueError('review_population_mismatch')
    for r in rows:
        v = reviews[str(r['index'])]
        if v['sample_id'] != r['sample_id'] or v.get('status') not in STATUS:
            raise ValueError('review_identity_or_status')
        if not v.get('observation') or v.get('human_ground_truth') is not False:
            raise ValueError('missing_observation_or_wrong_authority')
        if v.get('external_model_calls') != 0:
            raise ValueError('external_calls_not_zero')
        # 取证记录须覆盖首尾；不将整段解码说成助手逐帧看完。
        frames = v.get('viewed_frames', [])
        if frames != r['selected_frames'] or not frames or frames[0] != 0 or frames[-1] != len(r['pts']) - 1:
            raise ValueError('evidence_coverage')
        for i in frames + v.get('dense_evidence', {}).get('frames', []):
            if not isinstance(i, int) or not 0 <= i < len(r['pts']):
                raise ValueError('evidence_out_of_range')
        interval = v.get('suspect_interval_seconds')
        if interval and not 0 <= interval[0] <= interval[1] <= r['pts'][-1] + 1e-6:
            raise ValueError('interval_out_of_range')
        if v['status'] != 'usable_candidate' and not interval:
            raise ValueError('missing_suspect_interval')
        if sha256(r['source']['path']) != r['source']['sha256']:
            raise ValueError('source_hash_changed:' + r['sample_id'])
    return Counter(v['status'] for v in reviews.values())


def build(root, viewer):
    from PIL import Image
    root, viewer = Path(root).resolve(), Path(viewer).resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    reviews = json.loads((root/'reviews.json').read_text())
    counts = validate(manifest, reviews)
    # 人标仅用于显示对照，不参与本轮判定。原媒体已由既有只读页提供。
    humans = {v['sample_id']: v for v in json.loads((viewer/'human.json').read_text())['videos']}
    history = {}
    for name in ['comprehensive', 'specialists', 'v3', 'v6', 'qwen', 'feedback', 'regression']:
        p = viewer/(name+'.json')
        if p.exists():
            d = json.loads(p.read_text())
            history[name] = (d['title'], {v['sample_id']: v for v in d['videos']})
    assets = viewer/'assistant_visual_assets'
    assets.mkdir(exist_ok=True)
    videos, exports = [], {s: [] for s in STATUS}
    for r in manifest['rows']:
        v = reviews[str(r['index'])]; sid = r['sample_id']; human = humans[sid]
        source = Path(r['source']['path'])
        if (viewer/human['video_path']).resolve() != source.resolve():
            if sha256(viewer/human['video_path']) != r['source']['sha256']:
                raise ValueError('viewer_video_mismatch:' + sid)
        # 从实际看过的三条合页中裁出该条，展示证据不重新抽取另一套帧。
        page = root/'sheets'/f"{(r['index']-1)//3+1:03d}.jpg"
        y = (r['index']-1) % 3 * 780
        overview = assets/(sid+'_overview.jpg')
        with Image.open(page) as im:
            im.crop((0, y, 1536, y+780)).save(overview, quality=95)
        boards = [dict(url=str(overview.relative_to(viewer)), label='第一遍实际查看：12 张全范围帧')]
        dense = v.get('dense_evidence', {})
        for name in dense.get('pages', []):
            dst = assets/name
            shutil.copy2(root/'dense'/name, dst)
            boards.append(dict(url=str(dst.relative_to(viewer)), label='疑点加密帧；固定画面区域，保留周边参照'))
        category = v.get('category'); status = STATUS[v['status']]
        times = v.get('suspect_interval_seconds') or []
        evidence = dict(label='本轮助手复看记录', execution='succeeded', observation=v['observation'],
                        evidence_times=times, raw=v, evidence_boards=boards,
                        overview_times=[r['pts'][i] for i in v['viewed_frames']])
        comparisons = [dict(version=name, title=title, status=items.get(sid, {}).get('status', 'not_in_batch'))
                       for name, (title, items) in history.items()]
        record = dict(sample_id=sid, source=dict(path=str(source), sha256=r['source']['sha256']),
                      status=v['status'], observation=v['observation'],
                      interval=times, viewed_frames=v['viewed_frames'], dense_evidence=dense,
                      human_ground_truth=False, training_eligible=False, external_model_calls=0)
        exports[v['status']].append(record)
        videos.append(dict(sample_id=sid, id=sid, task=r['task'], task_name=r['task_name'],
            environment=human['environment'], video_path=human['video_path'], poster='',
            status=status, original_status=v['status'], physical_decision=v['observation'],
            issue_types=[category] if category and status != 'ok' else [],
            issue_labels=[REASONS[category]] if category and status != 'ok' else [],
            observation_types=[category] if category else [], custom_reason='', findings=[evidence],
            human_status=human['human_status'], human_reasons=human['human_reasons'], human_custom=human['human_custom'],
            source_sha256=r['source']['sha256'], comparison=comparisons, training_eligible=False,
            notes='当前助手直接看帧后的判断；不是人工真值。'+
                ('另看了疑点加密帧。' if dense else '本条看了首尾在内的 12 张帧，短暂异常仍可能遗漏。')))
    statuses = dict(Counter(v['status'] for v in videos))
    tasks = [dict(id=t, name=next(v['task_name'] for v in videos if v['task']==t),
                  total=sum(v['task']==t for v in videos), problem=sum(v['task']==t and v['status']=='problem' for v in videos))
             for t in sorted({v['task'] for v in videos})]
    tasks.sort(key=lambda t: (-t['problem'], t['id']))
    envs = [dict(id=e,total=len(group),**dict(Counter(v['status'] for v in group)))
            for e in sorted({v['environment'] for v in videos})
            for group in [[v for v in videos if v['environment']==e]]]
    reasons = [dict(id=k,label=label,count=sum(k in v['issue_types'] and v['status']=='problem' for v in videos),
                    observed=sum(k in v['observation_types'] for v in videos)) for k,label in REASONS.items()]
    data = dict(id='assistant_visual',title='本轮助手复看 · 360条',catalog=[],total=len(videos),videos=videos,
                review_kind='assistant_visual',taxonomy_mode='physical',scope_label='未调用模型接口',
                statuses=statuses,tasks=tasks,environments=envs,reasons=reasons,
                note='360 条逐条看了 12 张全范围帧；其中 12 条加密复看。没有调用外部模型接口，不是 360 条逐帧播放审查',
                exclusion_note='不跟随指令、初始图像不对、无关物体本身不作为剔除理由。未检出只表示本轮没看出，不证明物理正确。')
    atomic_json(viewer/'assistant_visual.json', data)
    export_dir = root/'export'; export_dir.mkdir(exist_ok=True)
    for status, records in exports.items():
        atomic_json(export_dir/(status+'.json'), dict(status=status,total=len(records),videos=records,
                    authority='assistant_visual_candidates',training_eligible=False))
    receipt = dict(videos=360,counts=dict(counts),external_model_calls=0,source_hashes_verified=360,
                   assistant_review_records=360,overview_frames=360*12,
                   dense_videos=sum(bool(v.get('dense_evidence')) for v in reviews.values()),
                   dense_frames=sum(len(v.get('dense_evidence',{}).get('frames',[])) for v in reviews.values()),
                   reviews_sha256=sha256(root/'reviews.json'),manifest_sha256=sha256(root/'manifest.json'),
                   human_ground_truth=False,training_eligible=False,
                   partition_disjoint=True,all_sources_retained=True,
                   method='12 original frames per video plus selected dense intervals; not every-frame visual review',
                   exports={p.name:sha256(p) for p in sorted(export_dir.glob('*.json'))})
    atomic_json(root/'verification.json', receipt)
    for p in export_dir.glob('*.json'):shutil.copy2(p,assets/p.name)
    atomic_json(assets/'verification.json', receipt)
    return receipt


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--viewer',required=True)
    a=p.parse_args();print(json.dumps(build(a.root,a.viewer),ensure_ascii=False))

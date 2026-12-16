"""将冻结的人标/模型结果放进同一份反馈页面。只转展示，不改原判断。

历史路由与人标类别并非一一对应；不能确定的保留在自由原因，显示原路由。
人标正常、模型未检出、物理正确是三件事，统计不把它们混为训练真值。
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from video2data.shared.storage.local import atomic_json, atomic_bytes, sha256
from video2data.core.web.backend.resources import asset_path, page_path

EXCLUDED = {'instruction_not_followed', 'incorrect_initial_image'}
CATEGORIES = {
    'unrelated_drone': '出现无关物体（无人机）',
    'unrelated_non_drone': '出现无关物体（非无人机）',
    'object_movement': '出现目标物体移动',
    'target_sudden_appearance': '突然生成目标物体',
    'pronounced_fisheye': '鱼眼视角明显',
    'viewpoint_clipping': '视角移动穿模',
    'blurry_video_clipping': '视频模糊穿模',
    '__custom': '自由填写原因',
    '__missing': '未填写原因',
}
LANE_NAMES = {'appearance': '出现/消失', 'static_drift': '静态物体漂移',
              'scene_change': '场景突变', 'deformation': '形态变化', 'penetration': '穿透'}


def read_human(path):
    text = Path(path).read_text()
    match = re.search(r'<script id="feedback-data" type="application/json">(.*?)</script>', text, re.S)
    if not match:
        raise ValueError('human_feedback_data_missing')
    data = json.loads(match.group(1))
    if len({r['sample_id'] for r in data['videos']}) != len(data['videos']):
        raise ValueError('duplicate_human_sample')
    return data


def human_row(row):
    codes = [x for x in row['issue_types'] if x not in EXCLUDED]
    if row.get('custom_reason') or row.get('notes'):
        codes = list(dict.fromkeys(codes + ['__custom']))
    if row['status'] == 'problem' and not row['issue_types'] and not codes:
        codes = ['__missing']
    status = row['status']
    if status == 'problem' and not codes:
        status = 'excluded'
    if codes == ['__missing']:
        status = 'uncertain'
    return dict(row, status=status, issue_types=codes, issue_labels=[CATEGORIES.get(c, c) for c in codes],
                original_status=row['status'], excluded_reasons=[x for x in row['issue_types'] if x in EXCLUDED],
                findings=[], observation_types=codes, physical_decision='未重新确认物理异常',
                origin='human', execution='historical', training_eligible=False)


def model_base(human, source):
    return dict(sample_id=human['sample_id'], id=human['id'], task=human['task'], task_name=human['task_name'],
                environment=human['environment'], prompt=human['prompt'], video_path=human['video_path'], poster=human['poster'],
                source_sha256=source['source_sha256'], status='ok', issue_types=[], issue_labels=[], custom_reason='',
                notes='', findings=[], observation_types=[], original_status=None, excluded_reasons=[],
                human_status=human['status'], human_reasons=human['issue_labels'], human_custom=human.get('custom_reason', ''),
                origin='model', execution='succeeded', physical_decision='旧模型结果，未按新分类重跑', training_eligible=False)


def historical_row(human, row, kind):
    out = model_base(human, row)
    status = row.get('status', row.get('disposition'))
    out['original_status'] = status
    out['status'] = {'abnormal': 'problem', 'reject': 'problem', 'review': 'uncertain',
                     'retain': 'ok', 'no_visible_anomaly': 'ok'}.get(status, 'incomplete')
    if kind == 'comprehensive':
        # 综合版没有这套细分类别，保存窗口原判断，不伪造逐类检查覆盖。
        for window in row.get('windows', []):
            out['findings'].append(dict(category='__custom', label='旧综合检查', raw=window))
        if out['status'] in {'problem', 'uncertain'}:
            out['issue_types'] = ['__custom']
            out['custom_reason'] = '旧综合版未按人标类别输出，展开查看原判断。'
    else:
        for lane, result in row.get('lanes', {}).items():
            judgment = result.get('judgment') or {}
            state = judgment.get('status')
            # 只有“静态漂移”能确定归入运动。出现/消失、实体穿透不冒充目标出现或相机穿模。
            category = 'object_movement' if lane == 'static_drift' else '__custom'
            subject = judgment.get('subject', '')
            if lane == 'appearance' and re.search(r'无人机|机身|旋翼', subject):
                category = 'unrelated_drone'
            elif lane == 'penetration' and re.search(r'相机|镜头|视点|视角', subject):
                category = 'viewpoint_clipping'
            frames = judgment.get('evidence_frames', [])
            out['findings'].append(dict(category=category, label='旧版：'+LANE_NAMES.get(lane, lane),
                status=state, observation=judgment.get('reason', ''), subject=judgment.get('subject', ''),
                evidence_frames=frames, raw=judgment, primary=result.get('primary_judgment'), recheck=result.get('recheck_judgment')))
            if state in {'clear_anomaly', 'uncertain'}:
                out['issue_types'].append(category)
                out['observation_types'].append(category)
                if category == '__custom':
                    out['custom_reason'] += ('；' if out['custom_reason'] else '') + LANE_NAMES.get(lane, lane) + '：' + judgment.get('reason', '')
        out['issue_types'] = list(dict.fromkeys(out['issue_types']))
    out['issue_labels'] = [CATEGORIES[c] for c in out['issue_types']]
    out['notes'] = '旧路由不完全对应人标类别；无法准确对应的放入自由原因。原异常数量和原回复保留。'
    return out


def current_row(human, row, taxonomy=False):
    out = model_base(human, row)
    physical = row.get('physical_result', '未执行')
    out['original_status'] = physical
    out['physical_decision'] = physical
    out['status'] = {'异常候选':'problem', '待确认':'uncertain', '未完成':'incomplete', '未执行':'unreviewed', '未检出明显异常':'ok'}.get(physical, 'incomplete')
    out['execution'] = 'succeeded' if all(r.get('execution') == 'succeeded' for r in row['results'].values()) else 'incomplete'
    for lane, result in row['results'].items():
        judgment = result.get('judgment') or {}
        out['findings'].append(dict(label=lane+' · 本路结论', observation=judgment.get('summary', ''),
                                    error=result.get('error'), execution=result.get('execution'), raw=judgment))
        for finding in judgment.get('findings', []):
            if taxonomy:
                category = finding['category']
            else:
                category = {'independent_drone':'unrelated_drone', 'camera_body_or_propeller':'unrelated_drone',
                            'foreground_mechanical_part':'unrelated_non_drone', 'relative_object_motion':'object_movement'}.get(finding['kind'], '__custom')
            times = [row['pts'][i] for i in finding.get('referenced_frames',finding['evidence_frames']) if 0 <= i < len(row['pts'])]
            presented = dict(finding, category=category, label=CATEGORIES[category], evidence_times=times, raw=finding)
            # 稳定性一路只看首中尾连续小段。跨小段的差异不能证明突然消失或变形。
            # 这是独立的展示/剔除策略；原模型回答、原批次状态不改，单独注明降为复核的原因。
            if taxonomy:
                presented = evidence_policy(presented, lane, row.get('evidence', {}).get(lane, []))
            out['findings'].append(presented)
            out['observation_types'].append(category)
            if presented['physical_status'] in {'anomaly', 'uncertain'}:
                out['issue_types'].append(category)
                if category == '__custom':
                    out['custom_reason'] += ('；' if out['custom_reason'] else '') + finding['observation']
    out['issue_types'] = list(dict.fromkeys(out['issue_types']))
    out['observation_types'] = list(dict.fromkeys(out['observation_types']))
    out['issue_labels'] = [CATEGORIES[c] for c in out['issue_types']]
    out['notes'] = '类别是观察记录；只有明确的画面异常才进入异常候选。无人机出现、普通物体运动不自动剔除。'
    if taxonomy:
        states = [f['physical_status'] for f in out['findings'] if 'physical_status' in f]
        out['status'] = 'problem' if 'anomaly' in states else ('unreviewed' if physical=='未执行' else 'incomplete' if out['execution']!='succeeded' else 'uncertain' if 'uncertain' in states else 'ok')
        out['physical_decision'] = {'problem':'异常候选','uncertain':'待确认','incomplete':'未完成','unreviewed':'未执行','ok':'未检出明显异常'}[out['status']]
        out['selection_policy'] = 'feedback-evidence-selection-v1'
    return out


def evidence_policy(finding, lane, evidence):
    result = dict(finding, selection_flags=[])
    if lane=='stability' and finding['physical_status']=='anomaly':
        selected=[e for e in evidence if e['frame'] in finding.get('referenced_frames',finding['evidence_frames'])]
        bursts={e.get('burst') for e in selected}
        if not selected or None in bursts or len(bursts)!=1:
            result['selection_flags'].append('cross_burst_gap_not_continuous_evidence')
            result['model_physical_status']=finding['physical_status']
            result['physical_status']='uncertain'
            result['selection_note']='模型报异常，但证据跨过未观察的时间段；先复核，不据此剔除。'
    return result


def statistics(rows):
    """图表均从本版本记录计算；多标签按视频去重。排除项不变成正常负例。"""
    counts = Counter(r['status'] for r in rows)
    tasks = []
    for task in sorted({r['task'] for r in rows}):
        group = [r for r in rows if r['task'] == task]
        tasks.append(dict(id=task, name=group[0]['task_name'], total=len(group),
                          problem=sum(r['status'] == 'problem' for r in group)))
    tasks.sort(key=lambda r: (-r['problem']/r['total'], r['id']))
    reasons = [dict(id=c, label=label, count=sum(r['status']=='problem' and c in r['issue_types'] for r in rows),
                    observed=sum(c in r.get('observation_types', []) for r in rows)) for c,label in CATEGORIES.items()]
    environments = [dict(id=e, total=sum(r['environment']==e for r in rows),
                         **{s:sum(r['environment']==e and r['status']==s for r in rows) for s in counts}) for e in ['indoor','outdoor']]
    return dict(total=len(rows), statuses=dict(counts), tasks=tasks, reasons=reasons, environments=environments)


def build(human_html, history, qwen, output, new=None):
    human = read_human(human_html); output = Path(output); output.mkdir(parents=True, exist_ok=True)
    history = Path(history); qwen = Path(qwen)
    q = json.loads((qwen/'index.json').read_text()); qrows = {r['sample_id']:r for r in q['rows']}
    base = {r['sample_id']:r for r in human['videos']}
    if set(qrows) != set(base): raise ValueError('qwen_population_mismatch')
    versions = [('human','人标 · 去掉两项后',[human_row(r) for r in human['videos']],'历史人标；不是物理异常真值')]
    for name,title,file in [('comprehensive','早期综合检查','physical_v2_index.json'),
                            ('specialists','早期五路检查','specialists_v1_index.json'),
                            ('v3','V3 · 五路完整版','old_index.json'),('v6','V6 · 证据复查版','new_index.json')]:
        data = json.loads((history/file).read_text()); rows = {r['sample_id']:r for r in data['rows']}
        if set(rows) != set(base): raise ValueError('history_population_mismatch')
        if any(rows[s]['source_sha256'] != qrows[s]['source_sha256'] for s in base): raise ValueError('history_source_mismatch')
        versions.append((name,title,[historical_row(base[s],rows[s],name) for s in base],'冻结的历史结果；只是换展示，没有重新判断'))
    versions.append(('qwen','Qwen · 上轮三路检查',[current_row(base[s],qrows[s]) for s in base],'已有结果；按观察与异常分开展示'))
    if new and (Path(new)/'index.json').exists():
        data = json.loads((Path(new)/'index.json').read_text()); rows = {r['sample_id']:r for r in data['rows']}
        if set(rows) != set(base) or any(rows[s]['source_sha256'] != qrows[s]['source_sha256'] for s in base): raise ValueError('new_population_mismatch')
        versions.append(('feedback','Qwen · 人标分类筛查',[current_row(base[s],rows[s],True) for s in base], '新实验；真实完成状态见每条记录'))
    template = page_path('feedback_review.html').read_text()
    catalog = [dict(id=n,title=t) for n,t,_,_ in versions]
    comparison = {s:[dict(version=n,title=t,status=next(r for r in rows if r['sample_id']==s)['status']) for n,t,rows,_ in versions] for s in base}
    media = output/'media'; media.mkdir(exist_ok=True)
    for s,r in qrows.items():
        source = Path(r['source']['path'])
        if sha256(source) != r['source_sha256']: raise ValueError('video_source_changed')
        link = media/source.name
        if not link.exists(): link.symlink_to(source)
    for name,title,rows,note in versions:
        for r in rows:
            r['video_path'] = 'media/'+Path(qrows[r['sample_id']]['source']['path']).name
            # 不依赖用户下载目录旁边存在 first_frames；没有可用海报时让视频本身出首帧。
            r['poster'] = ''; r['comparison'] = comparison[r['sample_id']]
            r['human_status'] = base[r['sample_id']]['status']
            r['human_reasons'] = [CATEGORIES.get(c,c) for c in base[r['sample_id']]['issue_types'] if c not in EXCLUDED]
            r['human_custom'] = base[r['sample_id']].get('custom_reason','')
            if name not in {'qwen','feedback'}:
                pts = qrows[r['sample_id']]['pts']
                for f in r['findings']:
                    f['evidence_times'] = [pts[i] for i in f.get('evidence_frames',[]) if isinstance(i,int) and 0<=i<len(pts)]
        data = dict(id=name,title=title,note=note,catalog=catalog,**statistics(rows),videos=rows,
                    taxonomy_mode='human' if name=='human' else 'direct' if name=='feedback' else 'legacy',
                    source_sha256=sha256(human_html),excluded=sorted(EXCLUDED))
        if name in {'comprehensive','specialists','v3','v6'}:
            source_file=dict(comprehensive='physical_v2_index.json',specialists='specialists_v1_index.json',v3='old_index.json',v6='new_index.json')[name]
            source_data=json.loads((history/source_file).read_text())
            models={source_data['model']} if source_data.get('model') else {r.get('model') for r in source_data['rows']}
            if len(models)==1 and None not in models:data['model_id']=next(iter(models))
        atomic_json(output/(name+'.json'),data)
        rendered = template.replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('<','\\u003c'))
        atomic_bytes(output/(name+'.html'),rendered.encode())
        if name=='human': atomic_bytes(output/'index.html',rendered.encode())
        if name=='feedback':
            atomic_json(output/'selection_manifest.json', dict(version='feedback-evidence-selection-v1',
                scope='候选筛选清单；不删除原文件，不作为人工真值或训练准入',
                groups={status:[dict(sample_id=r['sample_id'],source_sha256=r['source_sha256'],video=r['video_path'],
                                  categories=r['issue_types'],custom_reason=r['custom_reason']) for r in rows if r['status']==status]
                        for status in ['problem','uncertain','incomplete','unreviewed','ok']},
                training_eligible=False))
    for file in ['feedback_review.js']:
        (output/file).write_text(asset_path(file).read_text())
    summary = {n:statistics(rows) for n,_,rows,_ in versions}
    atomic_json(output/'statistics.json',summary)
    # 同一入口按页码展示各轮，第一页保留原始人标；不改各轮 JSON。
    from .feedback_book import build as build_book
    build_book(output, human_html)
    return {n:v['statuses'] for n,v in summary.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--human-html',required=True);parser.add_argument('--history',required=True)
    parser.add_argument('--qwen',required=True);parser.add_argument('--output',required=True);parser.add_argument('--new')
    args=parser.parse_args()
    print(json.dumps(build(args.human_html,args.history,args.qwen,args.output,args.new),ensure_ascii=False,indent=2))

if __name__=='__main__': main()

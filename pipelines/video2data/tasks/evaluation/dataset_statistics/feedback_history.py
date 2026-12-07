"""核对 DeepSeek 历史快照并补入反馈页；不调用模型、不覆盖历史判断。"""
import argparse
from collections import Counter
import json
from pathlib import Path

from video2data.common.storage.local import atomic_json, read_json, sha256
from . import feedback_review as view

MODEL = 'deepseek-v4.1-flash-1017-h20'
FULL = [('comprehensive','physical_v2_index.json'),('specialists','specialists_v1_index.json'),
        ('v3','old_index.json'),('v6','new_index.json')]


def audit(viewer, history, pilot):
    viewer, history, pilot = map(Path, (viewer, history, pilot))
    reference = {v['sample_id']:v for v in read_json(viewer/'qwen.json')['videos']}
    human = {v['sample_id']:v for v in read_json(viewer/'human.json')['videos']}
    inventory = []
    for page, filename in FULL:
        path=history/filename; source=read_json(path); display=read_json(viewer/(page+'.json'))
        rows={r['sample_id']:r for r in source['rows']}
        models={source.get('model')} if source.get('model') else {r['model'] for r in rows.values()}
        if models!={MODEL}:raise ValueError('historical_model_not_confirmed:'+page)
        if set(rows)!=set(reference):raise ValueError('historical_population_changed:'+page)
        for row in display['videos']:
            raw=rows[row['sample_id']]
            if raw['source_sha256']!=row['source_sha256'] or raw['source_sha256']!=reference[row['sample_id']]['source_sha256']:
                raise ValueError('historical_source_changed')
            expected=view.historical_row(human[row['sample_id']],raw,page)['status']
            if expected!=row['status']:raise ValueError('historical_decision_changed')
        display['model_id']=MODEL
        display['history_source']=dict(file=filename,sha256=sha256(path),samples=len(rows),
                                      source_hashes_match=True,decisions_match=True)
        atomic_json(viewer/(page+'.json'),display)
        inventory.append(dict(id=page,title=display['title'],included=True,samples=len(rows),model=MODEL,
                              status='逐条结果已收录，模型名、源哈希和原判断已核对',source=display['history_source']))

    # 这8条是全量前的独立试验，不能用它的回答替代后来360条的同名视频。
    summary=read_json(pilot/'pilot-summary.json'); records=[]; receipts=[]
    for item in summary:
        sid=item['sample_id'];path=pilot/(sid+'.json');snapshot=read_json(path);raw=snapshot['selected']
        if snapshot['model']!=MODEL or snapshot['expected']!=len(summary) or not snapshot['finished']:
            raise ValueError('pilot_metadata_mismatch')
        if raw['sample_id']!=sid or raw['status']!=item['status'] or raw['source_sha256']!=reference[sid]['source_sha256']:
            raise ValueError('pilot_source_or_decision_changed')
        row=view.historical_row(human[sid],raw,'specialists')
        row.update(video_path=reference[sid]['video_path'],poster='',human_status=human[sid]['status'],
                   human_reasons=human[sid]['issue_labels'],human_custom=human[sid].get('custom_reason',''),
                   comparison=reference[sid]['comparison'],
                   notes='DeepSeek证据复查的8条先行试验；与随后360条全量结果分别保存，不互相代替。')
        frames={e['frame']:e['pts'] for key in ['evidence','verification_evidence'] for e in snapshot['prepared'].get(key,[])}
        for finding in row['findings']:
            finding['evidence_times']=[frames[i] for i in finding.get('evidence_frames',[]) if i in frames]
        records.append(row);receipts.append(dict(file=path.name,sha256=sha256(path)))
    expected=read_json(pilot/(summary[0]['sample_id']+'.json'))['counts']
    counts=Counter(r['status'] for r in records)
    if counts!=Counter({{'abnormal':'problem','review':'uncertain','no_visible_anomaly':'ok'}[k]:v for k,v in expected.items()}):
        raise ValueError('pilot_counts_changed')
    page=dict(id='deepseek_pilot8',title='DeepSeek1017 · 8条先行试验',model_id=MODEL,
              population_scope='subset',scope_label='8条先行试验',
              note='2026-10-29，全量前的8条独立试验；此页保留本次原结果',
              taxonomy_mode='legacy',excluded=sorted(view.EXCLUDED),catalog=[],videos=records,
              history_source=dict(files=receipts,samples=len(records),source_hashes_match=True,decisions_match=True),
              **view.statistics(records))
    atomic_json(viewer/'deepseek_pilot8.json',page)
    inventory.append(dict(id=page['id'],title=page['title'],included=True,samples=len(records),model=MODEL,
                          status='补入8条逐条结果；含第一轮、复查和最终合并判断',source=page['history_source']))
    # 已找到汇总/启动记录，但没有逐条原回答的项目，明确不冒充已收录。
    inventory.extend([
        dict(id='pilot6',title='DeepSeek · 最早6条先行试验',included=False,samples=6,status='本地找到汇总；逐条原回答未收录'),
        dict(id='pilot_v4_v5',title='DeepSeek · V4/V5小批试验',included=False,samples=None,status='找到启动脚本，尚未核实完整结果'),
        dict(id='caption_comparison',title='DeepSeek · 360条Caption对照',included=False,samples=360,status='找到完成汇总；逐条Caption未收录，不计入异常筛查数量'),
        dict(id='early_task_checks',title='初版Caption / 多段画面检查',included=False,samples=360,status='找到两批逐条记录；含指令和任务完成度，尚未整理为单独页面'),
    ])
    report=dict(included_deepseek_rounds=5,all_historical_experiments_collected=False,entries=inventory,
                note='本次核对本地历史快照；不代表远端目录已完整盘点。',
                remote_status='本次H20免交互SSH认证未通过，旧8145页返回502；未对远端原文件作完整性声明')
    atomic_json(viewer/'history_inventory.json',report)
    return dict(included_deepseek_rounds=5,pilot_counts=dict(counts),all_collected=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['viewer','history','pilot']:p.add_argument('--'+k,required=True)
    a=p.parse_args();print(json.dumps(audit(a.viewer,a.history,a.pilot),ensure_ascii=False))

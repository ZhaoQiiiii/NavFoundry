"""按用户当前排除项选人标样本，再对照各轮冻结输出，不重做推理。

“视频被列为候选”只说明入选；原因相符、物理异常成立需要另外核对。
原始人标没有时间标签，复看时间单列为AI观察，不能回填为人工标注。
"""
import argparse
import copy
from collections import Counter
import html
import json
from pathlib import Path
from urllib.parse import quote

from video2data.shared.storage.local import atomic_json, read_json, sha256
from . import feedback_review as view

EXCLUDED = {'instruction_not_followed', 'unrelated_drone', 'incorrect_initial_image'}
STATUS = {'problem':'异常候选','uncertain':'待确认','ok':'未检出','incomplete':'未完成',
          'unreviewed':'未执行','not_in_batch':'未参与这轮'}


def select(rows):
    selected=[];missing=[];excluded=[]
    for row in rows:
        if row['status']!='problem':continue
        codes=[c for c in row['issue_types'] if c not in EXCLUDED]
        if row.get('custom_reason') or row.get('notes'):codes=list(dict.fromkeys(codes+['__custom']))
        if codes:selected.append((row,codes))
        elif not row['issue_types']:missing.append(row)
        else:excluded.append(row)
    return selected,missing,excluded


def build(viewer, human_html, visual_review, notes):
    viewer=Path(viewer);human=view.read_human(human_html)
    selected,missing,excluded=select(human['videos'])
    book=read_json(viewer/'book_manifest.json')
    pages=[p for p in book['pages'] if p['id']!='original']
    snapshots={p['id']:read_json(viewer/(p['id']+'.json')) for p in pages}
    by_version={name:{r['sample_id']:r for r in d['videos']} for name,d in snapshots.items()}
    earlier=read_json(visual_review);reviews={r['sample_id']:r for r in earlier['rows']}
    commentary=read_json(notes)
    rows=[];matrix=[];totals={p['id']:Counter() for p in pages}
    for original,codes in selected:
        sid=original['sample_id'];latest=by_version['regression'].get(sid) or by_version['feedback'][sid]
        source_hash=latest['source_sha256']
        old_review=reviews.get(sid)
        if old_review and old_review['source_sha256']!=source_hash:raise ValueError('visual_review_source_changed')
        records={}
        for page in pages:
            r=by_version[page['id']].get(sid)
            if r and r['source_sha256']!=source_hash:raise ValueError('version_source_changed')
            state=r['status'] if r else 'not_in_batch';totals[page['id']][state]+=1
            records[page['id']]=dict(status=state,href=page['href']+'?sample='+quote(sid),
                                    reason=(r.get('custom_reason') or '；'.join(r['issue_labels'])) if r else '')
        row=copy.deepcopy(original)
        row.update(status='problem',original_status=original['status'],video_path=latest['video_path'],poster='',
                   source_sha256=source_hash,issue_types=codes,issue_labels=[view.CATEGORIES[c] for c in codes],
                   observation_types=codes,human_status='problem',human_reasons=[view.CATEGORIES[c] for c in codes],
                   human_custom=original.get('custom_reason',''),physical_decision='原人标剩余问题；是否物理异常另行确认',
                   comparison=[dict(version=p['id'],title=p['title'],status=records[p['id']]['status']) for p in pages],
                   training_eligible=False,excluded_reasons=[c for c in original['issue_types'] if c in EXCLUDED],
                   findings=[],notes='本页排除三类，只比较剩余标签；没有修改任何模型结论。')
        explanation=commentary['rows'].get(sid,{})
        row['findings'].append(dict(label='本次对照说明（AI整理）',observation=explanation.get('finding','')+' '+explanation.get('comparison',''),
                                    raw=dict(original_human=original,comparison_note=explanation)))
        if old_review:
            row['findings'].append(dict(label='此前AI复看记录（不是人标时间）',
                observation=old_review['observation']+' '+old_review['agreement'],
                evidence_times=old_review.get('focus',[]),raw={k:old_review.get(k) for k in ['observation','agreement','issue_interval','focus','uncertainty','verdict']}))
        for page in pages:
            saved=by_version[page['id']].get(sid)
            if not saved:continue
            row['findings'].append(dict(label=page['title']+' · '+STATUS[saved['status']],
                observation=saved.get('custom_reason') or saved.get('physical_decision',''),
                raw=dict(status=saved['status'],original_status=saved.get('original_status'))))
            for f in saved['findings']:
                f=copy.deepcopy(f);f['label']=page['title']+' · '+f.get('label',f.get('category','模型记录'))
                row['findings'].append(f)
        rows.append(row)
        matrix.append(dict(sample_id=sid,name=explanation.get('name',original['task_name']),
                           labels=row['issue_labels'],custom=original.get('custom_reason',''),
                           comparison=explanation,versions=records,
                           prior_visual_interval=old_review.get('focus') if old_review else None,
                           interval_source='此前AI复看范围，非人工标注时间'))
    cohort=dict(selected=len(rows),excluded_only=len(excluded),missing_reason=len(missing),
                human_normal=sum(r['status']=='ok' for r in human['videos']))
    report=dict(excluded=sorted(EXCLUDED),cohort=cohort,missing_reason_ids=[r['sample_id'] for r in missing],
                versions=pages,counts={k:dict(v) for k,v in totals.items()},rows=matrix,
                accuracy=None,note='只计人标问题视频是否入选，不把入选数当作原因正确或物理异常准确率。',
                sources=dict(human_sha256=sha256(human_html),visual_review_sha256=sha256(visual_review),notes_sha256=sha256(notes),
                             versions={p['id']:sha256(viewer/(p['id']+'.json')) for p in pages}),
                model_source_hashes_match=True,human_has_full_source_hash=False)
    atomic_json(viewer/'target_comparison.json',report)
    data=dict(id='human_focus',title='排除三类后 · 人标8条逐项对照',taxonomy_mode='human',
              note='目标物体移动6条、其他非无人机物体1条、画面视角抖动1条；另1条未写原因单列。原始95条问题不改',
              exclusion_note='本页排除不跟随指令、出现无关无人机、初始图像不对；混合标签保留其他原因',
              catalog=[],videos=rows,excluded=sorted(EXCLUDED),comparison_report=report,**view.statistics(rows))
    data['reasons']=[r for r in data['reasons'] if r['id'] not in EXCLUDED]
    atomic_json(viewer/'human_focus.json',data)
    return dict(cohort=cohort,counts=report['counts'],accuracy=None)


def render(template, data):
    """沿用反馈统计页；在图表前加同样本跨版本表，点击单元格查原记录。"""
    report=data['comparison_report'];esc=html.escape
    # 8条先行试验没有包含这批8条，单列说明，避免零覆盖看起来像全部正常。
    pages=[p for p in report['versions'] if report['counts'][p['id']].get('not_in_batch',0)<len(report['rows'])]
    columns=''.join('<th>'+esc(p['title'])+'</th>' for p in pages)
    body=[]
    for row in report['rows']:
        sid=quote(row['sample_id']);cells=[]
        for p in pages:
            record=row['versions'][p['id']]
            cells.append('<td><a href="'+esc(record['href'],quote=True)+'">'+STATUS[record['status']]+'</a></td>')
        label='；'.join(row['labels'])+(('：'+row['custom']) if row['custom'] else '')
        body.append('<tr><td><a href="human_focus.html?sample='+sid+'">'+esc(row['name'])+'</a><br><code>'+esc(row['sample_id'])+'</code></td><td>'+esc(label)+'</td>'+''.join(cells)+'</tr>')
    totals=''.join('<td>候选 '+str(report['counts'][p['id']].get('problem',0))+'<br>待确认 '+str(report['counts'][p['id']].get('uncertain',0))+'</td>' for p in pages)
    block='<section class="target-comparison"><h2>同一条视频，各轮怎么判断</h2><p class="muted small">这里看最终是否入选。新版本选中的推车、双木门，理由主要是形变，不能直接算找对了人标的“目标移动”。点名称看人标、此前复看和模型原回答。</p><div class="table-wrap"><table><thead><tr><th>视频</th><th>原人标剩余原因</th>'+columns+'</tr></thead><tbody>'+''.join(body)+'<tr><th colspan="2">这8条的入选统计</th>'+totals+'</tr></tbody></table></div><p class="muted small">DeepSeek 8条先行试验未包含这些视频，不作比较。另有1条人标未写原因，不归为正常或异常真值。</p></section>'
    missing='、'.join('<a href="index.html?sample='+quote(sid)+'">查看未写原因的视频</a>' for sid in report['missing_reason_ids'])
    cohort=report['cohort']
    block='<p class="note">原人标95条问题中，'+str(cohort['excluded_only'])+'条只包含这三类原因，'+str(cohort['selected'])+'条还有其他具体原因，'+str(cohort['missing_reason'])+'条未写原因。'+missing+'。原来的95条和每轮模型结果均保留。</p>'+block
    # 先把结论写在列表里；模型长回答和原字段放到视频弹窗中查。
    notes=[]
    for row in report['rows']:
        item=row['comparison']
        notes.append('<div class="finding"><a href="human_focus.html?sample='+quote(row['sample_id'])+'"><strong>'+esc(row['name'])+'</strong></a><p>'+esc(item.get('finding',''))+'</p><p class="muted">'+esc(item.get('comparison',''))+'</p></div>')
    block+='<section style="margin-top:28px"><h2>逐条对照说明</h2><p class="muted small">以下是原回答与此前AI复看的对照，不是新增人工标注。时间指此前复看的范围，原人标没有填写时间点。</p>'+''.join(notes)+'</section>'
    text=template.replace('同一批 360 条','排除三类后的同样本对照')
    text=text.replace('<div class="charts">',block+'<div class="charts">',1)
    return text.replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('<','\\u003c'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['viewer','human-html','visual-review','notes']:p.add_argument('--'+k,required=True)
    a=p.parse_args();print(json.dumps(build(a.viewer,a.human_html,a.visual_review,a.notes),ensure_ascii=False))

"""将诊断实验、历史结果与单独的AI复看意见放在一起，不改模型判定。"""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
from video2data.common.storage.local import atomic_json,atomic_bytes,read_json
from video2data.web.backend.resources import asset_path, page_path

LABEL={'problem':'异常候选','uncertain':'待确认','ok':'未检出','incomplete':'未完成'}


def checks_status(checks):
    states={f['physical_status'] for c in checks for f in (c['result'].get('judgment') or {}).get('findings',[])}
    return '异常候选' if 'anomaly' in states else '待确认' if 'uncertain' in states else '未完成' if any(c['result']['execution']!='succeeded' for c in checks) else '未检出'


def build(derived,viewer,notes_file):
    derived=Path(derived);viewer=Path(viewer);data=read_json(derived/'index.json');notes=read_json(notes_file)
    baseline=read_json(viewer/'feedback.json');old={r['sample_id']:r for r in baseline['videos']}
    current=read_json(viewer/'regression.json');cur={r['sample_id']:r for r in current['videos']}
    h=html.escape;sections=[];variants=[]
    for sid,n in notes['reviews'].items():
        r=next(x for x in data['rows'] if x['sample_id']==sid)
        cur[sid]['analyst_review']=n
        v=[]
        for label,test in [('同帧原提示重测',lambda c:c['task']['name']=='old_prompt_repeat'),
                           ('同帧新提示',lambda c:c['task']['name'].startswith('same_frames_')),
                           ('连续帧原提示',lambda c:c['task']['name'].startswith('old_prompt_continuous_')),
                           ('连续帧新提示',lambda c:c['task']['name'].startswith('continuous_'))]:
            checks=[c for c in r['checks'] if test(c)]
            if checks:v.append((label,checks_status(checks)))
        variants.append(dict(sample_id=sid,comparisons=v))
        figure=''
        if n.get('figure'):
            src=Path(n['figure']).resolve();dest=viewer/(sid+'_diagnosis.jpg')
            if not dest.exists():dest.symlink_to(src)
            figure=f'<a href="{dest.name}"><img class="figure" src="{dest.name}" alt="原帧对照"></a>'
        raw_old=[f for f in old[sid]['findings'] if f.get('label','').endswith('本路结论')]
        rows=''.join(f'<tr><td>{h(a)}</td><td>{h(b)}</td></tr>' for a,b in v)
        times=''.join(f'<button onclick="seek(\'{h(sid)}\',{float(t)})">{float(t):.2f} 秒</button>' for t in n.get('times',[]))
        sections.append(f'''<section class="card"><h2>{h(n['title'])}</h2>
<video id="{h(sid)}" src="{h(cur[sid]['video_path'])}" controls preload="metadata" playsinline></video>
<div class="times">{times}</div><p><b>AI逐帧复看：</b>{h(n['observation'])}</p>
<p><b>原来为什么没报：</b>{h(n['old_failure'])}</p><p><b>这次是否真的改好：</b>{h(n['assessment'])}</p>
<table><thead><tr><th>对照条件</th><th>模型结果（非正确性结论）</th></tr></thead><tbody>{rows}</tbody></table>
{figure}<p><a href="regression.html?sample={sid}">查看每次原回答、原始输入帧和时间点 →</a></p>
<details><summary>修改前的原回答</summary><pre>{h(json.dumps(raw_old,ensure_ascii=False,indent=2))}</pre></details></section>''')
    table=[]
    for r in data['rows']:
        if r['cohort']!='human18':continue
        sid=r['sample_id'];n=notes['reviews'].get(sid,{})
        table.append(f'<tr><td><a href="regression.html?sample={sid}">{h(r["human"]["task_name"])} · {sid[-6:]}</a></td><td>{h("；".join(r["human"]["issue_labels"]))}</td><td>{LABEL[old[sid]["status"]]}</td><td>{LABEL[r["status"]]}</td><td>{h(n.get("assessment","未逐条重新裁定；不能用类别名直接当物理真值。"))}</td></tr>')
    counts=data['human18_summary'];oldcounts=Counter(old[r['sample_id']]['status'] for r in data['rows'] if r['cohort']=='human18')
    count_text=lambda v:'、'.join(f'{LABEL[k]} {n} 条' for k,n in v.items())
    summary=dict(human18_before=dict(oldcounts),human18_after=counts,focus_variants=variants,
        checked_calls=data['expected_calls'],accuracy=None,limitation=notes['limitation'])
    atomic_json(viewer/'diagnosis_summary.json',summary)
    current['videos']=list(cur.values());atomic_json(viewer/'regression.json',current)
    template=page_path('feedback_review.html').read_text().replace('同一批 360 条','18 条回归 + 2 条诊断')
    atomic_bytes(viewer/'regression.html',template.replace('__DATA__',json.dumps(current,ensure_ascii=False).replace('<','\\u003c')).encode())
    css='''body{font:16px/1.7 system-ui,sans-serif;background:#f5f7fb;color:#223047;margin:0}main{max-width:1180px;margin:auto;padding:30px 22px}h1{font-size:28px}h2{font-size:22px}a{color:#3658ad}nav{display:flex;gap:20px;flex-wrap:wrap}.card{background:white;border:1px solid #dce3ed;border-radius:12px;padding:24px;margin:22px 0}video{width:100%;max-height:460px;background:#111}.figure{width:100%;margin:16px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:400px;overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border-bottom:1px solid #dce3ed;padding:10px;text-align:left;vertical-align:top}button{margin:8px 8px 0 0;padding:7px 12px;background:#eef2fb;border:1px solid #c8d3e7;border-radius:6px;cursor:pointer}.notice{border-left:4px solid #b97919;padding:12px 18px;background:#fff8ea}.scroll{overflow:auto}@media(max-width:700px){main{padding:18px 12px}.card{padding:16px}.scroll table{min-width:700px}}'''
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>木架、盒子与18条回归</title><style>{css}</style><main>
<nav><a href="index.html">人标与历史版</a><a href="regression.html">本轮20条明细</a><a href="feedback.html">修改前360条</a></nav>
<h1>木架和盒子为什么没筛出来</h1><p>{h(notes['conclusion'])}</p>
<div class="notice">{h(notes['limitation'])}</div><section class="card"><h2>这次怎么查</h2>
<p>两条诊断视频各192帧，逐帧解码复看。保留4 FPS的原输入；增加2秒内、最多48张连续原帧的重叠窗口，每张原帧至少覆盖一次。只划分析范围，不导出新切片。</p>
<p>提示词对照沿用同一批已保存图片与同一输出Schema。分类、证据、模型原判断和程序规则分开。统一入口本轮返回了多个服务实例指纹，单次差异不能全部归因于提示词。</p>
<p>本轮20条：18条历史人标问题 + 木架和盒子两条额外诊断，共141次成功回复；2个网络错误单独重试。没有扩大到360条。</p></section>
{''.join(sections[:2])}<section class="card"><h2>18条回归结果</h2><p>修改前：{h(count_text(oldcounts))}；修改后：{h(count_text(counts))}。下表保留每条人标原因。这里的“未检出”是模型输出，不是人工证明正常。</p>
    <div class="scroll"><table><thead><tr><th>视频</th><th>原人标原因</th><th>修改前</th><th>修改后</th><th>复看备注</th></tr></thead><tbody>{''.join(table)}</tbody></table></div></section>
{''.join(sections[2:])}<p>原回复和历史结果不修改。AI复看单独记录，不冒充人工标注。未自动删除任何原视频。</p>
</main><script>function seek(id,t){{const v=document.getElementById(id);v.currentTime=t;v.pause();}}</script></html>'''
    atomic_bytes(viewer/'diagnosis.html',body.encode())
    atomic_bytes(viewer/'feedback_review.js',asset_path('feedback_review.js').read_bytes())
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--derived',required=True);p.add_argument('--viewer',required=True);p.add_argument('--notes',required=True);a=p.parse_args()
    print(json.dumps(build(a.derived,a.viewer,a.notes),ensure_ascii=False))

"""把一次独立模型实验加到既有报告中，历史结果文件保持原样。

输入是已落盘的 index / request / response，不调用模型。人标只在展示端关联。
"""
import argparse
import json
from pathlib import Path
import statistics as numeric

from video2data.common.storage.local import atomic_json, read_json, sha256
from .feedback_review import read_human, current_row, statistics
from .feedback_book import build as build_book


def export(root, viewer, human_html, page_id='qwen35_4b'):
    root=Path(root).resolve(); viewer=Path(viewer).resolve()
    if page_id != 'qwen35_4b':
        raise ValueError('unregistered_experiment_page')
    cfg=read_json(root/'input.json'); index=read_json(root/'index.json')
    human=read_human(human_html); humans={r['sample_id']:r for r in human['videos']}
    originals=read_json(viewer/'feedback.json'); prior={r['sample_id']:r for r in originals['videos']}
    rows={r['sample_id']:r for r in index['rows']}
    if set(rows)!=set(humans) or set(rows)!=set(prior):
        raise ValueError('comparison_population_mismatch')
    if any(r['source_sha256']!=prior[s]['source_sha256'] for s,r in rows.items()):
        raise ValueError('comparison_source_mismatch')
    assets=viewer/(page_id+'_assets'); assets.mkdir(exist_ok=True)
    baselines={}
    for version in ['v3','v6','feedback','assistant_visual']:
        path=viewer/(version+'.json')
        if path.exists(): baselines[version]={r['sample_id']:r for r in read_json(path)['videos']}
    def link(path, name):
        dest=assets/name; dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.is_symlink() and dest.resolve()!=path.resolve():
            raise ValueError('experiment_asset_changed')
        if not dest.exists(): dest.symlink_to(path)
        return str(dest.relative_to(viewer))
    output=[]
    for sid,row in rows.items():
        item=current_row(humans[sid],row,True)
        item['video_path']=prior[sid]['video_path']; item['poster']=''
        item['notes']='Qwen3.5-4B；单张时序拼图。与上一版使用相同视频和抽帧，但输入格式不同。'
        item['comparison']=[]
        for version,baseline in baselines.items():
            match=baseline.get(sid)
            if match: item['comparison'].append(dict(version=version,title=version,status=match['status'],reasons=match.get('issue_labels',[])))
        for finding in item['findings']:
            if ' · 本路结论' not in finding.get('label',''): continue
            lane=finding['label'].split(' · ')[0]; state=root/'samples'/sid/lane/'latest.json'
            finding['seconds']=row['results'][lane].get('seconds')
            if not state.exists(): continue
            saved=read_json(state)
            for a in saved['artifacts']:
                path=root/a['path']
                if path.name in {'request.json','response.json','receipts.json'}:
                    finding.setdefault('artifact_links',[]).append(dict(label=path.name,url=link(path,a['path'])))
                if path.name=='contact_sheet.jpg':
                    finding['model_input_board']=dict(url=link(path,a['path']),label='实际发送的时序拼图（点击放大）',sha256=a['sha256'])
        # 单帧识物只用于排查拼图影响，不参与三路合并或异常数量。
        control=root/'single_frame_controls'/(sid+'.json')
        if control.exists():
            probe=read_json(control);e=probe['evidence'];image_path=Path(e['path'])
            if sha256(image_path)!=e['sha256']: raise ValueError('control_frame_changed')
            response=probe.get('response',{});choices=response.get('choices',[])
            item['findings'].append(dict(label='单帧识物控制 · 不参与筛选',seconds=probe['seconds'],
                observation=choices[0]['message']['content'] if choices else probe.get('error','未完成'),
                evidence_times=[e['pts']],raw=probe,
                input_frames=[dict(frame=e['frame'],pts=e['pts'],url=link(image_path,f'controls/{sid}.jpg'))]))
        titles={'motion':'物体相对运动','presence':'出现与消失','stability':'画面稳定性'}
        for f in item['findings']:
            label=f.get('label','')
            for lane,title in titles.items():
                if label==lane+' · 本路结论':f['label']=title+' · 本路结论'
        output.append(item)
    verification=read_json(root/'verification.json') if (root/'verification.json').exists() else None
    focus=read_json(viewer/'human_focus.json')['videos'] if (viewer/'human_focus.json').exists() else []
    focus_ids={r['sample_id'] for r in focus}
    latency={}
    for lane in ['presence','motion','stability']:
        values=sorted(r['results'][lane]['seconds'] for r in index['rows'] if r['results'].get(lane,{}).get('execution')=='succeeded')
        if values: latency[lane]=dict(count=len(values),mean_seconds=numeric.mean(values),median_seconds=numeric.median(values),p95_seconds=values[min(len(values)-1,int(.95*len(values)))])
    comparison=[]
    for name,group in [*baselines.items(),(page_id,{r['sample_id']:r for r in output})]:
        comparison.append(dict(version=name,**statistics(list(group.values())),
            historical_focus_count=len(focus_ids),historical_focus_selected=sum(group[s]['status']=='problem' for s in focus_ids if s in group),
            historical_focus_uncertain=sum(group[s]['status']=='uncertain' for s in focus_ids if s in group)))
    summary=dict(latency=latency,versions=comparison,scope='同视频对照；历史8条是宽泛问题标签，不是已确认物理异常；助手复看也不是人工真值',
                 completed_calls=index['execution_counts'].get('succeeded',0),expected_calls=len(output)*3,
                 notes=['多图和视频输入被服务拒绝，改用单张时序拼图；这不是严格模型单变量实验。',
                        '拼图会缩小各帧；空白格和不同时间小段不是视频内容。模型对这些布局可能有误解，需对照原图。',
                        '单帧识物控制只排查输入影响，不参与筛选。'])
    if (root/'runtime_summary.json').exists(): summary['runtime']=read_json(root/'runtime_summary.json')
    if (root/'report.md').exists(): summary['report_href']=page_id+'_assets/report.md'
    atomic_json(root/'model_comparison_summary.json',summary)
    data=dict(id=page_id,title='Qwen3.5-4B · 时序拼图筛查',model_id=cfg['settings']['model']['model'],
              catalog=[],taxonomy_mode='direct',human_label='原始人标（仅供对照，不参与模型请求）',videos=output,**statistics(output),
              execution_counts=index['execution_counts'],verification=verification,
              note='相同360条，三路检查：出现消失、相对运动、画面稳定性。入口限制单图，原抽帧按时间拼成一张图；不是只换模型的对照',
              exclusion_note='不跟随指令、无关无人机、初始图像不对不作为物理异常。单纯模糊和抖动另记，不因此剔除。',
              scope_label='单图入口实验；未人工确认',comparison_contract=read_json(root/'comparison_contract.json'),experiment_summary=summary)
    atomic_json(viewer/(page_id+'.json'),data)
    atomic_json(root/'selection.json',dict(groups={s:[dict(sample_id=r['sample_id'],source_sha256=r['source_sha256']) for r in output if r['status']==s]
                for s in ['problem','uncertain','incomplete','unreviewed','ok']},human_review=False,training_eligible=False))
    build_book(viewer,human_html)
    return dict(statuses=data['statuses'],execution_counts=index['execution_counts'],page=str(viewer/(page_id+'.html')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--viewer',required=True);p.add_argument('--human-html',required=True)
    a=p.parse_args(); print(json.dumps(export(a.root,a.viewer,a.human_html),ensure_ascii=False))

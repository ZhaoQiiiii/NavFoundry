"""只读展示同一个原视频的历史 Caption、新 Caption 与两版专项判断。"""
from pathlib import Path
from video2data.common.storage.local import read_json, safe_child, sha256
from video2data.tasks.evaluation.dataset_statistics.screening_comparison import report
from .resources import page_path

ROUTES={'/comparison','/api/annotation-comparison','/comparison-video','/comparison-frame'}


def dispatch(server,route,query,plan):
    if route not in ROUTES:return False
    if route=='/comparison':server.send_file(page_path('annotation_comparison.html'));return True
    configured=plan.get('annotation_comparison')
    if not configured:return server.reply(404,{'error':'comparison_not_configured'}) or True
    root=Path(configured)
    try:
        index=read_json(root/'index.json');sid=query.get('sample',[None])[0]
        row=next((r for r in index['rows'] if r['sample_id']==sid),None)
        if route=='/api/annotation-comparison':
            result={k:v for k,v in index.items() if k!='rows'}
            result['rows']=[{k:r[k] for k in ('sample_id','task','dataset','candidate','old_screening','new_screening')}|
                            {'caption_execution':r['caption']['execution']} for r in index['rows']]
            result['execution']=read_json(root/'execution.json') if (root/'execution.json').exists() else {'status':'not_started'}
            result['verification']=read_json(root/'verification.json') if (root/'verification.json').exists() else None
            result['effectiveness']=report(root)
            # 历史人工标签是独立参考，不覆盖冻结批次中的模型或人工复核状态。
            human_path=plan.get('human_feedback_comparison')
            if human_path:
                human=read_json(Path(human_path))
                actual={r['sample_id']:r['source_sha256'] for r in index['rows']}
                labelled={r['sample_id']:r['source_sha256'] for r in human['rows']}
                if len(labelled)!=len(human['rows']) or actual!=labelled:
                    raise ValueError('human_comparison_source_mismatch')
                result['human_comparison']=human
            if sid:
                if not row:raise ValueError('unknown_sample')
                result['selected']=row
                result['prepared']=read_json(root/'samples'/sid/'prepared.json')
                cfg=read_json(root/'input.json');source=next(r for r in cfg['rows'] if r['sample_id']==sid)
                result['original_instruction']=source['source'].get('instruction')
                result['evidence_scope']={'last_pts':source['pts'][-1],'source_frames':len(source['pts']),'image_side':cfg['settings']['max_image_side']}
            server.reply(200,result)
        elif route=='/comparison-video':
            if not row:raise ValueError('unknown_sample')
            path=Path(row['source_path'])
            if sha256(path)!=row['source_sha256']:raise ValueError('source_changed')
            server.send_file(path)
        else:
            path=safe_child(root/'samples',query.get('path',[''])[0])
            if path.suffix!='.jpg' or not path.is_file():raise ValueError('frame_not_found')
            server.send_file(path)
    except (ValueError,FileNotFoundError,KeyError):server.reply(404,{'error':'comparison_record_unavailable'})
    return True

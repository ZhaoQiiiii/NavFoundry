"""独立解析修复：读取冻结原回复，不调用模型、不修改旧文件。

仅整理模型已有的帧引用与已写出的自由原因。每个引用仍须对应实际输入帧，
接口无回复、非法 JSON 和语义冲突不伪装成正常。输出可回查到原请求/回复哈希。
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from video2data.common.storage.local import atomic_json, read_json, sha256
from video2data.tasks.annotation.vlm_caption import feedback_criteria as op
from video2data.tasks.evaluation.dataset_statistics import feedback_criteria as ev


def run(root, output):
    root=Path(root).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    cfg=read_json(root/'input.json');prepared={r['sample_id']:r for r in read_json(root/'prepared.json')['rows']}
    rows=[];errors=[];audit=[];counts=Counter()
    for human in cfg['rows']:
        sid=human['sample_id'];source=prepared[sid];results={}
        if source['source']['sha256']!=human['source_sha256']:raise ValueError('manifest_source_mismatch')
        if sha256(source['source']['path'])!=source['source']['sha256']:raise ValueError('source_hash_mismatch')
        for e in {e['path']:e for e in source['overview']+source['dense']}.values():
            if sha256(e['path'])!=e['sha256']:raise ValueError('frame_hash_mismatch')
        for lane in op.LANES:
            latest=read_json(root/'samples'/sid/lane/'latest.json')
            result=dict(execution='failed',judgment=None,source_execution=latest['result']['execution'],source_error=latest['result'].get('error'),human_review='unreviewed',training_eligible=False)
            try:
                for f in latest['artifacts']:
                    if sha256(root/f['path'])!=f['sha256']:raise ValueError('artifact_hash_mismatch')
                response=next(root/f['path'] for f in latest['artifacts'] if f['path'].endswith('/response.json'))
                request=next(root/f['path'] for f in latest['artifacts'] if f['path'].endswith('/request.json'))
                saved=read_json(response);req=read_json(request)
                if req['model']['model']!=cfg['settings']['model']['model']:raise ValueError('model_name_mismatch')
                if req.get('human_labels_in_request') is not False:raise ValueError('human_label_boundary_not_recorded')
                if saved['choices'][0].get('finish_reason')=='length':raise ValueError('model_output_truncated')
                evidence=source['dense'] if lane=='stability' else source['overview']
                if req['evidence']!=evidence:raise ValueError('request_evidence_mismatch')
                result.update(execution='succeeded',judgment=op.parse(saved['choices'][0]['message']['content'],lane,evidence))
                audit.append(dict(sample_id=sid,lane=lane,response=str(response),response_sha256=sha256(response),request_sha256=sha256(request)))
            except Exception as exc:
                result['error']=str(exc) if str(exc).replace('_','').isalnum() and len(str(exc))<90 else type(exc).__name__
                errors.append(dict(sample_id=sid,lane=lane,error=result['error']))
            results[lane]=result;counts[result['execution']]+=1
        rows.append(dict(human,results=results,**ev.compare(human,results),source=source['source'],pts=source['pts'],
                         evidence={l:source['dense'] if l=='stability' else source['overview'] for l in op.LANES}))
    report=dict(updated_at=datetime.now(timezone.utc).isoformat(),rows=rows,execution_counts=dict(counts),summary=ev.evaluate(rows),
        parser_version=op.PARSER_VERSION,parser_sha256=sha256(op.__file__),source_batch=str(root),
        scope='同一批真实模型回复的解析修复，未重新推理；物理正确性未验收')
    atomic_json(output/'index.json',report)
    atomic_json(output/'response_audit.json',dict(records=audit,errors=errors,source_batch=str(root)))
    verification=dict(passed=not errors,checked_calls=len(audit),expected_calls=len(rows)*len(op.LANES),
        errors=errors,semantic_accuracy_verified=False,lineage_query_verified=False,parser_version=op.PARSER_VERSION)
    atomic_json(output/'verification.json',verification)
    return dict(counts=dict(counts),physical=report['summary']['physical_counts'],verification_passed=not errors)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(json.dumps(run(a.root,a.output),ensure_ascii=False,indent=2))

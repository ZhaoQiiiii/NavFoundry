"""Export measured run timings to JSON + CSV, without request bodies/secrets."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[4] / "pipelines"))
from video2data.core.publication import load_publication
from video2data.shared.tasks.evaluation.dataset_statistics import benchmark_report


def export(root,run_id,output):
    folder,manifest,rows=load_publication(root,run_id)
    data=benchmark_report(root,run_id,folder,manifest,rows)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    (output/'benchmark.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    records=data['detailed_timing'].get('records',[])
    by_id={r['id']:r for r in records}
    sums={}
    for row in records:
        stage=sample=None;parent=row
        while parent:
            if parent['kind']=='stage':stage=parent['labels'].get('name') or parent['labels'].get('name_key')
            if parent['kind']=='sample':sample=parent['labels'].get('sample_id')
            parent=by_id.get(parent['parent_id'])
        key=(stage or 'framework',sample or 'batch',row['name'])
        result=sums.setdefault(key,{'calls':0,'inclusive_seconds':0.,'exclusive_seconds':0.})
        result['calls']+=1
        result['inclusive_seconds']+=row['seconds']
        result['exclusive_seconds']+=row['self_seconds']
    with (output/'substeps.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream);writer.writerow(['stage','sample_id','operation','calls','inclusive_seconds','exclusive_seconds'])
        for (stage,sample,operation),values in sorted(sums.items()):
            writer.writerow([stage,sample,operation,values['calls'],round(values['inclusive_seconds'],6),round(values['exclusive_seconds'],6)])
    with (output/'model_requests.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream);writer.writerow(['sample_id','window_id','phase','seconds','input_tokens','output_tokens','finish_reason'])
        for call in data['model_requests']:
            usage=call.get('usage') or {}
            writer.writerow([call['sample_id'],call['window_id'],call['phase'],call['seconds'],usage.get('prompt_tokens'),usage.get('completion_tokens'),call.get('finish_reason')])
    return {'output':str(output),'samples':data['sample_count'],'spans':len(records),'requests':len(data['model_requests'])}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True);parser.add_argument('--run-id',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    print(json.dumps(export(args.root,args.run_id,args.output),ensure_ascii=False))

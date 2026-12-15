"""Five independent model lanes over a frozen Prompt/video evidence contract.

Every lane has its own process lock and results directory. Completed calls are
reused only after signatures and artifact hashes match. No old model judgments
or historical human answers enter inference. A model candidate is not a human
decision and cannot make a sample training-eligible.
"""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
import uuid

from video2data.common.storage.local import atomic_json, digest, locked, read_json, sha256
from video2data.common.inference.codex_cli import vision_call
from video2data.tasks.annotation.vlm_caption import prompt_video_screening as protocol
from video2data.tasks.processing.filter import prompt_video_evidence as media
from video2data.tasks.evaluation.dataset_statistics.prompt_video_screening import summarize


def repo_root():
    return Path(__file__).resolve().parents[3]


def rows(root):
    return [json.loads(line) for line in (Path(root)/'input.jsonl').read_text().splitlines()]


def verify_runtime(root):
    frozen = media.verify_frozen(root)
    if media.code_identity(repo_root()) != frozen['code_sha256']:
        raise ValueError('use_frozen_code_snapshot')
    return frozen


def cached(folder, signature):
    path = Path(folder)/'latest.json'
    if not path.exists():
        return None
    saved = read_json(path)
    if saved['signature'] != signature:
        raise ValueError('call_signature_changed_new_version_required')
    if saved['result']['execution'] != 'succeeded':
        return None
    for artifact in saved['artifacts']:
        if sha256(Path(folder)/artifact['path']) != artifact['sha256']:
            raise ValueError('successful_artifact_damaged')
    return saved['result']


def maas_call(folder, model, system, user, evidence, schema, *, endpoint=None):
    """Credentials stay in this process's environment, never in run files."""
    import requests
    key = os.environ.get('DIFF_MAAS_API_KEY')
    if not key:
        raise ValueError('maas_credential_environment_missing')
    endpoint = endpoint or os.environ.get('DIFF_MAAS_ENDPOINT', 'https://175.178.162.198:8070/v1/chat/completions')
    allowed = {'https://175.178.162.198:8070/v1/chat/completions',
               'http://119.45.181.200:8006/v1/chat/completions'}
    if endpoint not in allowed:
        raise ValueError('endpoint_not_allowlisted')
    content = [{'type':'text','text':user}]
    for frame in evidence:
        content += [{'type':'text','text':f"源帧{frame['source_frame']}，PTS {frame['pts_s']:.6f}秒"},
                    {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+
                        base64.b64encode(Path(frame['path']).read_bytes()).decode()}}]
    payload = dict(model=model, messages=[{'role':'system','content':system},
        {'role':'user','content':content}], temperature=0, max_tokens=6000,
        response_format={'type':'json_schema','json_schema':{'name':'prompt_video_screening',
                         'strict':True,'schema':schema}})
    if model.startswith('Qwen'):
        payload['chat_template_kwargs'] = {'enable_thinking':False}
    else:
        payload['reasoning_effort'] = 'none'
    session = requests.Session();session.trust_env = False
    started = time.monotonic()
    # TLS verification stays enabled. A local CA can be supplied explicitly.
    response = session.post(endpoint,json=payload,
        headers={'Authorization':'Bearer '+key,'X-Request-ID':str(uuid.uuid4())},
        timeout=360,verify=os.environ.get('DIFF_MAAS_CA_BUNDLE') or True)
    if response.status_code != 200:
        raise RuntimeError('maas_http_'+str(response.status_code))
    answer = response.json()
    receipt = dict(transport='diff_maas',requested_model=model,actual_model=answer.get('model'),
        identity_verified=answer.get('model')==model,
        identity_basis='service_response_model_not_weights_attestation',
        usage=answer.get('usage'),system_fingerprint=answer.get('system_fingerprint'),
        seconds=time.monotonic()-started, endpoint=endpoint)
    atomic_json(folder/'receipt.json',receipt)
    atomic_json(folder/'response.json',answer)
    if not receipt['identity_verified']:
        raise ValueError('maas_actual_model_mismatch')
    message = answer['choices'][0]['message']
    if answer['choices'][0].get('finish_reason') == 'length':
        raise ValueError('model_output_truncated')
    return message['content'], receipt


def execute_call(root, lane, row, window, phase, retry_failed=False):
    model = protocol.MODELS[lane]
    evidence = [f for f in row['frames'] if f['frame_id'] in window['frame_ids']]
    for frame in evidence:
        if sha256(frame['path']) != frame['sha256']:
            raise ValueError('evidence_changed')
    system = protocol.system_prompt(phase)
    user = protocol.user_prompt(row,window,evidence,phase)
    schema = protocol.output_schema([f['source_frame'] for f in evidence])
    signature = digest(dict(model=model,system=system,user=user,schema=schema,
                            evidence=[f['sha256'] for f in evidence],effort='medium'))
    parent = Path(root)/'models'/lane/'calls'/row['sample_id']/window['window_id']/phase
    old = cached(parent, signature)
    if old is not None:
        return old
    previous = read_json(parent/'latest.json') if (parent/'latest.json').exists() else None
    if previous and not retry_failed:
        return previous['result']
    attempts = list(parent.glob('attempt_*'))
    if len(attempts) >= 3:
        return previous['result']
    folder = parent/f'attempt_{len(attempts)+1:03d}'
    # CLI transport creates its directory itself.
    parent.mkdir(parents=True,exist_ok=True)
    started = time.monotonic()
    result = dict(execution='failed',phase=phase,window_id=window['window_id'],
                  sample_id=row['sample_id'],judgment=None,training_eligible=False)
    try:
        if lane in {'terra','luna'}:
            value,receipt = vision_call(folder,model,system+'\n'+user,
                [f['path'] for f in evidence],schema,timeout=600)
        else:
            folder.mkdir()
            value,receipt = maas_call(folder,model,system,user,evidence,schema)
        parsed = protocol.parse(value,evidence,phase,row)
        result.update(execution='succeeded',judgment=parsed,
                      identity=receipt.get('identity',receipt),usage=receipt.get('usage'))
    except Exception as exc:
        text = str(exc)
        result['error'] = text if text.replace('_','').isalnum() and len(text)<100 else type(exc).__name__
    folder.mkdir(exist_ok=True)
    atomic_json(folder/'request.json',dict(signature=signature,phase=phase,model=model,
        system=system,user=json.loads(user.split('\n',1)[1]),schema=schema,
        evidence=evidence,labels_in_input=False,peer_answers_in_input=False))
    result['seconds'] = time.monotonic()-started
    atomic_json(folder/'result.json',result)
    artifacts = [{'path':str(p.relative_to(parent)),'sha256':sha256(p)}
                 for p in folder.glob('*.json')]
    atomic_json(parent/'latest.json',dict(signature=signature,result=result,artifacts=artifacts))
    return result


def sample_results(root,lane,row):
    expected = len(row['windows'])*2
    results = []
    for window in row['windows']:
        for phase in ['prompt','physical']:
            p=Path(root)/'models'/lane/'calls'/row['sample_id']/window['window_id']/phase/'latest.json'
            if p.exists():
                results.append(read_json(p)['result'])
    return summarize(results,expected)


def report(root,lane):
    data=[]
    for row in rows(root):
        result=sample_results(root,lane,row)
        data.append(dict(sample_id=row['sample_id'],source_sha256=row['source_sha256'],**result))
    completed=sum(r['execution']=='succeeded' for r in data)
    result=dict(lane=lane,model=protocol.MODELS[lane],total=360,completed=completed,
        counts=dict(Counter(r['status'] for r in data)),
        complete=completed==360,verification_passed=False,
        human_confirmed=0,training_eligible=False,rows=data)
    atomic_json(Path(root)/'models'/lane/'index.json',result)
    return {k:v for k,v in result.items() if k!='rows'}


def run(root,lane,sample=None,limit=None,workers=1,retry_failed=False):
    root=Path(root).resolve();verify_runtime(root)
    if lane not in protocol.MODELS:
        raise ValueError('unknown_model_lane')
    if not 1<=workers<=8 or lane in {'terra','luna'} and workers!=1:
        raise ValueError('invalid_lane_concurrency')
    chosen=rows(root)
    if sample:
        chosen=[r for r in chosen if r['sample_id']==sample]
        if not chosen:raise ValueError('unknown_sample_id')
    if limit:chosen=chosen[:limit]
    directory=root/'models'/lane
    with locked(directory/'worker.lock'):
        started=time.time()
        atomic_json(directory/'execution.json',dict(status='running',pid=os.getpid(),
            started_at=started,lane=lane,selected_samples=len(chosen),workers=workers))
        def process(row):
            for w in row['windows']:
                for phase in ['prompt','physical']:
                    execute_call(root,lane,row,w,phase,retry_failed)
            return row['sample_id']
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures={pool.submit(process,r):r for r in chosen}
                for future in as_completed(futures):
                    future.result()
                    progress=report(root,lane)
                    print(json.dumps(progress,ensure_ascii=False),flush=True)
            progress=report(root,lane)
            atomic_json(directory/'execution.json',dict(status='completed' if progress['complete'] else 'partial',
                pid=os.getpid(),started_at=started,finished_at=time.time(),**progress))
            return progress
        except BaseException as exc:
            atomic_json(directory/'execution.json',dict(status='interrupted',pid=os.getpid(),
                lane=lane,started_at=started,error=type(exc).__name__))
            raise


def verify(root,lane):
    frozen=verify_runtime(root);counts=Counter();answers=0
    for row in rows(root):
        for window in row['windows']:
            evidence=[f for f in row['frames'] if f['frame_id'] in window['frame_ids']]
            for phase in ['prompt','physical']:
                parent=Path(root)/'models'/lane/'calls'/row['sample_id']/window['window_id']/phase
                if not (parent/'latest.json').exists():
                    counts['missing']+=1;continue
                saved=read_json(parent/'latest.json')
                if saved['result']['execution']!='succeeded':
                    counts['failed']+=1;continue
                cached(parent,saved['signature'])
                answer_path=next((parent/a['path'] for a in saved['artifacts'] if a['path'].endswith('/answer.json')),None)
                if answer_path:
                    raw=read_json(answer_path)
                else:
                    p=next(parent/a['path'] for a in saved['artifacts'] if a['path'].endswith('/response.json'))
                    raw=read_json(p)['choices'][0]['message']['content']
                if protocol.parse(raw,evidence,phase,row)!=saved['result']['judgment']:
                    raise ValueError('raw_answer_reparse_mismatch')
                counts['succeeded']+=1;answers+=1
    result=dict(passed=counts['missing']==0 and counts['failed']==0,
        sample_count=360,calls=dict(counts),raw_answers_reparsed=answers,
        input_sha256=frozen['input_sha256'],scope='execution_and_evidence_not_model_accuracy')
    atomic_json(Path(root)/'models'/lane/'verification.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','verify-input','run','resume','status','verify'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--lane',choices=list(protocol.MODELS))
    parser.add_argument('--evidence',type=Path)
    parser.add_argument('--generation',type=Path)
    parser.add_argument('--sample');parser.add_argument('--limit',type=int)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    if args.command=='prepare':result=media.freeze(args.root,args.evidence,args.generation,repo_root())
    elif args.command=='verify-input':result=media.verify_frozen(args.root,check_images=True)
    elif not args.lane:parser.error('--lane is required')
    elif args.command in {'run','resume'}:
        result=run(args.root,args.lane,args.sample,args.limit,args.workers,args.command=='resume')
    elif args.command=='verify':result=verify(args.root,args.lane)
    else:result=report(args.root,args.lane)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

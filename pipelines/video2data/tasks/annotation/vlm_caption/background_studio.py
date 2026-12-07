"""换景流程的真实MaaS步骤：Qwen观察、DeepSeek改写，不以助手复看充当API结果。"""
import json
from pathlib import Path
from video2data.common.inference import SharedModelClient
from video2data.common.storage.local import atomic_json,read_json,digest,sha256
from .scene_caption import caption_video

VERSION='background-vlm-v1'

def observe(video,folder,config):
    folder=Path(folder)
    client=SharedModelClient(config)
    try:
        return caption_video(video,folder,client,purpose='background_studio',samples=13)
    finally:
        # 原回答由caption算子保留；网络错误时同样保留失败收据，不写Key。
        if client.receipts:atomic_json(folder/'receipts.json',client.receipts)

def rewrite(caption,base_prompt,folder,config):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    instructions=('You rewrite a civilian aircraft video-generation prompt. Use the observed source caption only for '
      'visible aircraft appearance and temporal motion. The supplied base prompt controls target background, weather, '
      'subject and selected flight direction and overrides conflicting source details. Never copy the old environment. '
      'Never invent precise speed or distance, military activity, a product turntable, or a different aircraft. '
      'Return JSON with h3_prompt (one English paragraph) and explanation_zh (short Chinese explanation).')
    schema={'type':'object','properties':{'h3_prompt':{'type':'string'},'explanation_zh':{'type':'string'}},
            'required':['h3_prompt','explanation_zh'],'additionalProperties':False}
    payload={'model':config['model'],'temperature':0,'max_tokens':2000,'reasoning_effort':'none',
      'messages':[{'role':'system','content':instructions},{'role':'user','content':json.dumps(
        {'source_observation':caption['caption'],'fixed_requirements':base_prompt},ensure_ascii=False)}],
      'response_format':{'type':'json_schema','json_schema':{'name':'background_prompt','strict':True,'schema':schema}}}
    identity=digest({'version':VERSION,'payload':payload,'config':config,'source_sha256':caption['source_sha256']})
    target=folder/'rewrite.json'
    if target.exists():
        cached=read_json(target)
        if cached['identity']!=identity:raise ValueError('rewrite_changed_use_new_job')
        return cached
    atomic_json(folder/'request.json',{'identity':identity,'payload':payload,'source_sha256':caption['source_sha256']})
    client=SharedModelClient(config,require_vision=False)
    try:
        raw=client.post(payload,{'stage':'background_prompt_rewrite'})
        atomic_json(folder/'raw_response.json',raw)
        if raw['choices'][0].get('finish_reason')=='length':raise ValueError('rewrite_truncated')
        answer=json.loads(raw['choices'][0]['message']['content'])
        import jsonschema
        jsonschema.validate(answer,schema)
        if not 100<=len(answer['h3_prompt'])<=8000:raise ValueError('rewrite_length_invalid')
        result=dict(answer,identity=identity,model=raw['model'],source_sha256=caption['source_sha256'],
                    seconds=client.receipts[-1]['seconds'],role='model_rewrite_not_visual_acceptance')
        atomic_json(target,result);return result
    finally:
        if client.receipts:atomic_json(folder/'receipts.json',client.receipts)

def check_outputs(root,config):
    """只观察实际已返回文件。异常是复核候选，不能据此宣称已人工验收。"""
    root=Path(root);rows=[]
    for case in read_json(root/'plan.json')['cases']:
        folder=root/'cases'/case['id'];record=read_json(folder/'record.json')
        if record['status']!='complete':raise ValueError('output_not_complete')
        video=folder/'output.mp4'
        if sha256(video)!=record['output_sha256']:raise ValueError('output_hash_changed')
        value=observe(video,folder/'vlm_qwen38',config)
        rows.append({'case_id':case['id'],'caption':value['caption'],'anomalies':value['anomalies'],
          'model':value['model'],'seconds':value['seconds'],'source_sha256':value['source_sha256'],
          'status':'model_review_candidate' if value['anomalies'] else 'no_anomaly_in_sampled_frames',
          'human_accepted':False})
    atomic_json(root/'vlm_output_checks.json',{'version':VERSION,'rows':rows,'human_accepted':False})
    return rows

def main():
    import argparse,os,getpass
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['observe','rewrite','check']);p.add_argument('--config',required=True)
    p.add_argument('--root',required=True);p.add_argument('--video');p.add_argument('--caption');p.add_argument('--base-prompt')
    a=p.parse_args();config=read_json(a.config)
    key=config['api_key_env']
    if not os.environ.get(key):os.environ[key]=getpass.getpass('MaaS API Key (hidden): ')
    if a.action=='observe':
        if not a.video:p.error('--video required')
        result=observe(a.video,a.root,config)
    elif a.action=='rewrite':
        if not a.caption or not a.base_prompt:p.error('--caption and --base-prompt required')
        result=rewrite(read_json(a.caption),Path(a.base_prompt).read_text(),a.root,config)
    else:result=check_outputs(a.root,config)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

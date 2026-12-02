"""只筛生成画面的明显异常，任务完成度不参与这份名单。

输入：原视频、真实 PTS、连续分析范围和共享模型配置。
输出：原帧证据、模型原回答及 retain/exclude/review 建议。exclude 只从
候选清单排除，不删除原片；局部复看未确认的疑点留给人工，不硬判坏片。
"""
import json
import time
from pathlib import Path
import cv2
import numpy as np
from common.inference import SharedModelClient
from common.storage.local import atomic_json, digest
from common.io.video import sample_indices
from wm_pipeline.tasks.annotation.caption.client.vlm_client import img_to_data_url

VERSION = 'generated-physical-screen-v1'
CHECKS = {
    'appearance': '物体凭空出现、消失或复制',
    'static_drift': '应固定的物体相对地面或周围固定参照物自行滑动、漂移',
    'deformation': '物体结构明显变形、溶解或部件无原因改变',
    'penetration': '物体或相机明显穿过实体表面、发生不可能的互相穿透',
}
PROMPT = '''你只检查生成视频的明显画面异常，不评判导航任务完成与否。
只检查提供的四类问题。不要因为没绕过去、没落地、第三人称、距离不明、轨迹不好就判异常。
尤其检查物体凭空出现，以及固定物体相对地面/邻近固定参照物的位置改变。
相机运动、视差、透视、遮挡、出画/入画、正常门洞、运动模糊都不是异常；不能把图像坐标变化直接当漂移。
每项返回 clear_anomaly（前后画面有明确异常证据）、no_visible_anomaly（所见帧未见明显异常）、uncertain（确有可疑变化但看不清原因）。
没有值得怀疑的变化，不要仅因为单目视频无法证明物理正确而标 uncertain。
clear_anomaly 必须说明是哪一个物体、前后发生什么、使用哪些固定参照、为什么遮挡或相机运动解释不了，引用至少两个实际源帧。
只引用附图的原视频帧号。对截图之间未观察到的内容不做保证。不要输出推理过程，只给简短结论和指定 JSON。'''


def schema(indices):
    fields = dict(id={'type':'string','enum':list(CHECKS)}, status={'type':'string','enum':['clear_anomaly','no_visible_anomaly','uncertain']},
        object={'type':'string'}, reason={'type':'string'}, alternative_explanation={'type':'string'},
        evidence_frames={'type':'array','items':{'type':'integer','enum':indices}})
    props=dict(summary={'type':'string'},checks={'type':'array','items':{'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}})
    return {'type':'object','properties':props,'required':list(props),'additionalProperties':False}


def parse(text, indices):
    text=text.strip()
    if text.startswith('```'):text='\n'.join(text.splitlines()[1:-1])
    obj=json.loads(text)
    checks=obj.get('checks',[])
    if not isinstance(obj.get('summary'),str) or len(checks)!=len(CHECKS) or {c.get('id') for c in checks}!=set(CHECKS):
        raise ValueError('physical_checks_incomplete')
    for c in checks:
        if c.get('status') not in {'clear_anomaly','no_visible_anomaly','uncertain'}:raise ValueError('physical_status_invalid')
        if any(not isinstance(c.get(k),str) for k in ('object','reason','alternative_explanation')) or not c['reason'].strip():raise ValueError('physical_reason_invalid')
        ids=c.get('evidence_frames')
        if not isinstance(ids,list) or any(type(i) is not int or i not in indices for i in ids):raise ValueError('physical_evidence_invalid')
        if c['status']=='clear_anomaly' and (len(set(ids))<2 or not c['object'].strip() or not c['alternative_explanation'].strip()):
            raise ValueError('physical_temporal_evidence_missing')
    return obj


def decision(passes):
    """全段抽帧与局部复看同时报同类异常才建议筛除；不引入任务判断。"""
    first={c['id']:c for c in passes[0]['result']['checks']}
    confirms={c['id'] for p in passes[1:] for c in p['result']['checks'] if c['status']=='clear_anomaly'}
    excluded=[k for k,c in first.items() if c['status']=='clear_anomaly' and k in confirms]
    doubts=any(c['status']!='no_visible_anomaly' for p in passes for c in p['result']['checks'])
    return dict(disposition='exclude' if excluded else 'review' if doubts else 'retain', excluded_checks=excluded,
        physical_truth_verified=False,human_review='unreviewed',training_eligible=False,
        reason='全段和局部均发现同类异常，建议从候选清单筛除。' if excluded else '有疑点但证据未一致，单独待看。' if doubts else '本次所见画面未发现明显生成异常。')


def screen(source, pts, start, end, folder, model, max_frames=24, max_image_side=512):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if not 0<=start<end<=len(pts):raise ValueError('physical_range_invalid')
    cv2.setNumThreads(1)
    client=SharedModelClient({**model,'concurrency':1,'max_retries':1})
    passes=[]
    def call(phase,indices):
        evidence=[];content=[{'type':'text','text':json.dumps({'checks':CHECKS,'phase':phase},ensure_ascii=False)}]
        cap=cv2.VideoCapture(source['path']);began=time.monotonic()
        try:
            for i in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,frame=cap.read()
                if not ok:raise ValueError('physical_frame_unreadable')
                path=folder/f'frame_{i:06d}.jpg';cv2.imwrite(str(path),frame)
                evidence.append(dict(frame=i,pts=pts[i],image=path.name))
                content.extend([{'type':'text','text':f'原视频帧 {i}，时间 {pts[i]:.6f} 秒'}, {'type':'image_url','image_url':{'url':img_to_data_url(path,max_image_side,90)}}])
        finally:cap.release()
        extract_seconds=time.monotonic()-began
        payload=dict(model=model['model'],messages=[{'role':'system','content':PROMPT},{'role':'user','content':content}],temperature=0,max_tokens=1800,
            response_format={'type':'json_schema','json_schema':{'name':'physical_screening','strict':True,'schema':schema(indices)}})
        if model.get('reasoning_effort'):payload['reasoning_effort']=model['reasoning_effort']
        atomic_json(folder/(phase+'_request.json'),dict(prompt=PROMPT,checks=CHECKS,evidence=evidence,model=model['model'],max_image_side=max_image_side,max_tokens=1800,payload_sha256=digest(payload)))
        began=time.monotonic();response=client.post(payload,dict(sample_id=source['sample_id'],source_sha256=source['sha256'],phase='physical_'+phase))
        seconds=time.monotonic()-began
        atomic_json(folder/(phase+'_response.json'),response)
        atomic_json(folder/'service_receipts.json',client.receipts)
        if response['choices'][0].get('finish_reason')=='length':raise ValueError('physical_response_truncated')
        result=parse(response['choices'][0]['message']['content'],indices)
        p=dict(phase=phase,result=result,evidence=evidence,seconds=seconds,extract_seconds=extract_seconds)
        atomic_json(folder/(phase+'_result.json'),p);passes.append(p)
        return result
    indices=[start+i for i in sample_indices(pts[start:end],rate=3,limit=max_frames)]
    try:
        coarse=call('overview',indices)
        doubts=[c for c in coarse['checks'] if c['status']!='no_visible_anomaly' and c['evidence_frames']]
        if doubts:
            # 保留可疑的前后帧，并均匀补充它们之间的画面；不能只截中点丢掉前后证据。
            anchors=sorted({i for c in doubts for i in c['evidence_frames']})
            lo=max(start,min(anchors)-3);hi=min(end-1,max(anchors)+3)
            candidates=sorted(set(anchors)|set(np.linspace(lo,hi,max_frames,dtype=int).tolist()))
            extra=[i for i in candidates if i not in anchors]
            keep=max(0,max_frames-len(anchors));extra=[extra[i] for i in np.linspace(0,len(extra)-1,min(keep,len(extra)),dtype=int)] if extra else []
            call('recheck',sorted(set(anchors+extra)))
        value=dict(execution='succeeded',version=VERSION,source_sha256=source['sha256'],model=model['model'],passes=passes,**decision(passes))
    except Exception as error:
        import re
        message=str(error);reason=message if re.fullmatch('[a-z0-9_]{1,96}',message) else type(error).__name__
        atomic_json(folder/'service_receipts.json',client.receipts)
        value=dict(execution='failed',disposition='review',reason=reason,version=VERSION,source_sha256=source['sha256'],passes=passes,training_eligible=False,human_review='unreviewed')
    atomic_json(folder/'result.json',value)
    return value

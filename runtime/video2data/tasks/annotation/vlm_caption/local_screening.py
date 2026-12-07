"""自动定位和局部证据实验的模型算子。

不接收任务名、生成指令、历史人标或其他组的回答。A/B/C的系统提示和
输出结构相同；D只换系统提示。输入图片、原回复和服务回执分别留存。
"""
import json
import time
from pathlib import Path
import shutil
import base64
import io

from video2data.common.inference import SharedModelClient
from video2data.common.storage.local import atomic_json, digest, sha256
from . import feedback_temporal as baseline
from .visual_criteria import image_url

VERSION = 'local-evidence-v4'
LOCALIZE_PROMPT = '''按时间观察这些视频帧，只列出能跟踪的实体和附近参照，不评价异常，不猜生成任务。
最多选择3个主要前景物体，优先包含有接触点和明确部件的实体；同时保留正在出现的实体。
给同一物体固定id。在每个提供的帧中，只要可见就输出矩形框、清楚可见的接触点，及附近固定参照区域。
坐标使用0到1000的归一化坐标，框为[x左,y上,x右,y下]。contact为[x,y]；看不清则用空数组。
参考区域必须排除该物体，只包括同一个局部地面或同一个墙面；不要用包围物体的整幅背景。
plane只能为ground/wall/unknown。coplanar只在接触点与该参照确在同一平面且可见时为true。
遮挡时不猜位置，不从之后出现倒推之前存在。没有合适对象允许objects=[]并说明原因。
只输出规定JSON，所有描述中文。'''


def localization_schema(indices):
    coord={'type':'number','minimum':0,'maximum':1000}
    bbox={'type':'array','items':coord,'minItems':4,'maxItems':4}
    point={'type':'array','items':coord,'minItems':2,'maxItems':2}
    obs={'frame':{'type':'integer','enum':indices},'bbox':bbox,
         'contacts':{'type':'array','items':point,'maxItems':3},
         'reference_bbox':{'type':'array','items':coord,'minItems':0,'maxItems':4},
         'plane':{'type':'string','enum':['ground','wall','unknown']},
         'coplanar':{'type':'boolean'},'reference_description':{'type':'string'}}
    ob={'id':{'type':'string'},'name':{'type':'string'},'parts':{'type':'array','items':{'type':'string'},'maxItems':4},
        'observations':{'type':'array','items':{'type':'object','properties':obs,'required':list(obs),'additionalProperties':False},'minItems':1}}
    fields={'summary':{'type':'string'},'objects':{'type':'array','maxItems':3,'items':{'type':'object','properties':ob,'required':list(ob),'additionalProperties':False}}}
    return {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}


def validate_localization(value, evidence):
    import jsonschema
    jsonschema.validate(value,localization_schema([e['frame'] for e in evidence]))
    seen=set()
    for ob in value['objects']:
        if not ob['id'] or ob['id'] in seen:raise ValueError('duplicate_object_id')
        seen.add(ob['id']);frames=set()
        for o in ob['observations']:
            if o['frame'] in frames:raise ValueError('duplicate_anchor_frame')
            frames.add(o['frame'])
            for key in ['bbox','reference_bbox']:
                box=o[key]
                if key=='reference_bbox' and not box:continue
                if key=='reference_bbox' and len(box)==4 and (box[0]>=box[2] or box[1]>=box[3]):
                    # 参照出画不等于物体定位失败。保留原回答，失效参照不参与裁剪/平面拟合。
                    o['reference_bbox']=[];o['coplanar']=False;o['validation_note']='invalid_reference_region';continue
                if len(box)!=4 or not (box[0]<box[2] and box[1]<box[3]):raise ValueError('invalid_box')
            if o['coplanar'] and (o['plane']=='unknown' or not o['contacts'] or not o['reference_bbox']):
                o['coplanar']=False;o['validation_note']='plane_evidence_incomplete'
    return value


def fact_prompt(lane):
    focus=('逐对象记录出现、消失、复制和部件新增。' if lane=='presence' else
           '逐对象记录相对位移、部件形变、支撑关系、实体穿透和场景结构变化。')
    return ('只检查视频画面，不判断指令或首帧要求。'+focus+
        '先在before/after写可见事实，再作判断：对象是什么，参照是什么，哪个部件或接触点如何改变。'
        '区分观察到的运动和是否不合理。正常开门/行车、首帧已有物体、单纯鱼眼模糊不作为物理异常。'
        'normal_explanation必须包含可见的遮挡边界、入画路径或一致的透视证据；没有就写未见支持证据，不能凭空猜动力。'
        '发现具体疑点即可选uncertain；有明确生成矛盾才选anomaly；没有具体疑点选no_visible_anomaly；单纯画质问题选not_applicable。'
        '全画面与局部画面是同一原帧，只能引用提供的原帧号。连续窗口看整个过渡；不要将抽帧空隙当突变。'
        'first_frame_present指原视频帧0，没提供帧0则填uncertain。每个发现至少两帧证据。'
        '不确定的跟踪结果只供参考，不当作异常真值。summary中文一段，保留规定JSON全部字段。')


def crop_url(path,size):
    # 单对象画面保留空间分辨率，JPEG80控制传输体积；不缩小成拼图。
    from PIL import Image
    with Image.open(path) as im:
        im=im.convert('RGB');im.thumbnail((size,size));buffer=io.BytesIO();im.save(buffer,format='JPEG',quality=80)
    return 'data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()


def request(folder, model, settings, prompt, evidence, schema, parser, *, crops=None, track=None, purpose='check'):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    text='以下为按时间排序的原帧。只按这些证据回答。输出结构：'+json.dumps(schema,ensure_ascii=False)
    content=[{'type':'text','text':text}];crop_by_frame={}
    for e in crops or []:crop_by_frame.setdefault(e['frame'],[]).append(e)
    if track is not None:
        content.append({'type':'text','text':'独立光流跟踪的辅助记录（可能失效，不能当真值）：'+json.dumps(track,ensure_ascii=False)})
    for e in evidence:
        if sha256(e['path'])!=e['sha256']:raise ValueError('evidence_changed')
        content.extend([{'type':'text','text':f"原帧{e['frame']}，PTS {e['pts']:.6f}秒，原画面"},
                        {'type':'image_url','image_url':{'url':image_url(e['path'],settings['max_image_side'])}}])
        for c in crop_by_frame.get(e['frame'],[]):
            if sha256(c['path'])!=c['sha256']:raise ValueError('crop_changed')
            content.extend([{'type':'text','text':f"同一原帧{e['frame']}，对象 {c.get('object_name','')} 的固定区域放大，原图像素范围 {c.get('box')}；窗口内固定、不随物体居中"},
                            {'type':'image_url','image_url':{'url':crop_url(c['path'],settings['max_image_side'])}}])
    payload=dict(model=model['model'],messages=[{'role':'system','content':prompt},{'role':'user','content':content}],
        temperature=0,max_tokens=settings['max_tokens'],reasoning_effort='none',
        response_format={'type':'json_schema','json_schema':{'name':'local_evidence','strict':True,'schema':schema}})
    if model['model'].startswith('Qwen'):payload['chat_template_kwargs']={'enable_thinking':False}
    atomic_json(folder/'request.json',dict(version=VERSION,purpose=purpose,prompt=prompt,model=model,evidence=evidence,
        crops=crops or [],tracking=track,output_schema=schema,settings=settings,payload_sha256=digest(payload),
        crop_encoding={'max_side':settings['max_image_side'],'jpeg_quality':80},request_bytes=len(json.dumps(payload).encode()),
        human_labels_in_request=False,other_arm_answers_in_request=False))
    client=SharedModelClient({**model,'concurrency':1,'max_retries':0});started=time.monotonic()
    result=dict(execution='failed',judgment=None,human_review='unreviewed',training_eligible=False)
    try:
        response=client.post(payload,{'operator':VERSION,'purpose':purpose})
        atomic_json(folder/'response.json',response)
        if response['choices'][0].get('finish_reason')=='length':raise ValueError('model_output_truncated')
        value=response['choices'][0]['message']['content'];result.update(execution='succeeded',judgment=parser(value))
    except Exception as exc:
        value=str(exc);result['error']=value if value.replace('_','').isalnum() and len(value)<90 else type(exc).__name__
    result['seconds']=time.monotonic()-started
    atomic_json(folder/'receipts.json',client.receipts);atomic_json(folder/'result.json',result)
    return result


def localize(folder, evidence, model, settings):
    def parse(text):
        if text.strip().startswith('```'):text='\n'.join(text.strip().splitlines()[1:-1])
        return validate_localization(json.loads(text),evidence)
    return request(folder,model,{**settings,'max_tokens':8192},LOCALIZE_PROMPT,evidence,localization_schema([e['frame'] for e in evidence]),parse,purpose='automatic_localization')


def inspect(folder, evidence, lane, arm, model, settings, crops=None, track=None):
    prompt=fact_prompt(lane) if arm=='D' else baseline.prompt(lane)
    return request(folder,model,settings,prompt,evidence,baseline.schema(lane,[e['frame'] for e in evidence]),
                   lambda text:baseline.parse(text,lane,evidence),crops=crops,track=track,purpose=arm+'_'+lane)


def reuse(previous,folder,*,evidence,prompt,model,settings,parser,crops=None,track=None):
    """跨工程修复版本复用完全相同的模型输入。原请求/回答和生产者路径保留。

    仅忽略本地文件路径；帧号、PTS、内容哈希、提示、参数及跟踪记录必须一致。
    这不是新推理，当前耗时记0，原调用耗时单列。失败/损坏结果不复用。
    """
    from video2data.common.storage.local import read_json
    previous=Path(previous);folder=Path(folder)
    if not (previous/'latest.json').exists():return None
    saved=read_json(previous/'latest.json')
    if saved['result'].get('execution')!='succeeded':return None
    for a in saved['artifacts']:
        if sha256(previous/a['path'])!=a['sha256']:raise ValueError('reuse_artifact_damaged')
    request_path=next(previous/a['path'] for a in saved['artifacts'] if a['path'].endswith('/request.json'))
    response_path=next(previous/a['path'] for a in saved['artifacts'] if a['path'].endswith('/response.json'))
    q=read_json(request_path);raw=read_json(response_path)
    if crops is not None and q.get('version')!=VERSION:return None
    fields=lambda es:[(e['frame'],e['pts'],e['sha256']) for e in es]
    if q['prompt']!=prompt or q['model']!=model or q['settings']!=settings:return None
    if fields(q['evidence'])!=fields(evidence) or fields(q.get('crops',[]))!=fields(crops or []):return None
    if q.get('tracking')!=track or q.get('human_labels_in_request') is not False:return None
    if any(sha256(e['path'])!=e['sha256'] for e in [*evidence,*(crops or [])]):raise ValueError('reuse_evidence_damaged')
    value=parser(raw['choices'][0]['message']['content'])
    if value!=saved['result']['judgment']:return None
    folder.mkdir();shutil.copyfile(request_path,folder/'request.json');shutil.copyfile(response_path,folder/'response.json')
    result=dict(execution='succeeded',judgment=value,seconds=0.,reused=True,origin=str(request_path.parent),
        original_seconds=saved['result'].get('original_seconds',saved['result'].get('seconds')))
    atomic_json(folder/'result.json',result);return result

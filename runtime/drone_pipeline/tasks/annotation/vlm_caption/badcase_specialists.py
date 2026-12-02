"""一条调用只检查一类异常，证据固定；不从生成 Prompt 猜答案。

五路检查复用同一批原帧。物体在图像里移动不等于物体真的漂移，镜头
切换也不等于生成错误。输出只是可追溯的模型意见，保留人工复核边界。
"""
import json
import time
from functools import lru_cache
from pathlib import Path
from common.inference import SharedModelClient
from common.storage.local import atomic_json, digest
from wm_pipeline.tasks.annotation.caption.client.vlm_client import img_to_data_url
from . import badcase_evidence as ev

LANES = {
 'appearance': ('物体出现或消失', '只看物体是否无原因出现、消失、复制。逐段跟踪同一物体：原来是否已在画面里、是否被遮挡、是否从边缘入画、是否因靠近才看清。特别留意空表面上逐渐长出东西、白色斑块逐步长成实体。不能仅用“相机运动”解释物体由无到有，要具体指出遮挡物或入画位置。'),
 'static_drift': ('固定物体漂移', '只看原本固定的桌椅、建筑、路面设施等是否相对地面或相邻固定参照物自行移动。先判断相机运动，再比较物体与至少一个固定参照的相对位置。画面坐标变化、正常视差、独立运动的人或车辆不算异常。缺少参照时不要断定漂移。'),
 'scene_change': ('场景突然变化', '只看连续镜头的环境、背景或空间布局是否突然被替换、跳变、重置。检查背景结构是否仍可连续追踪。正常转弯、快速转头、遮挡后显露新区域、曝光变化不直接算异常。若只是剪辑切镜，应描述为切镜，不能仅凭切镜判物理异常；没有前后连续性依据时用 uncertain。'),
 'deformation': ('物体形态异常', '只看同一实体的结构、部件和身份是否不合理改变，例如融化、长出肢体、架子变机身。逐段比较轮廓和部件，不要把透视、运动模糊、遮挡、软物体正常形变算错。若原本只是小白点、后来变成复杂结构，要指出前后可见证据及是否仅是分辨率变化。'),
 'penetration': ('穿模或异常接触', '只看相机或实体是否穿进封闭的墙面、桌面、实体障碍，或者实体之间明显互穿。区分真正实体表面和门洞、开口、两物体之间的空隙。仅仅距离近、缝隙窄、无人机尺寸未知不算穿模，也不要求任务一定成功。'),
}
BASE = '''你是生成视频质检员，这次只负责指定的一类问题，其他问题不参与结论。
只根据按时间排列的原视频帧回答；它们是抽帧，不是每一帧。不要把没完成指令、视角不符、无法验证真实速度当成这里的生成异常。
先列出被检查物体/场景在前、中、后的实际变化，随后给结论。没有异常也必须引用观察过的帧和具体对象，禁止仅返回“无、没问题”。
status 只能是 clear_anomaly、no_visible_anomaly 或 uncertain。clear_anomaly 要有至少两个前后证据帧，以及为什么正常相机运动/遮挡等解释不成立。uncertain 表示看到了疑点但不足以下结论；不要因单目视频无法证明所有物理规律而一律 uncertain。
不要输出长推理过程，只输出要求的 JSON。生成指令和之前模型结论不提供，以免答案带入。'''


def prompt(lane, protocol=None):
    return BASE+'\n本次唯一检查项：'+LANES[lane][0]+'。\n'+LANES[lane][1]+(ev.GUIDE if protocol == ev.PROTOCOL else '')


def schema(indices, protocol=None):
    fields = dict(lane={'type':'string','enum':list(LANES)}, status={'type':'string','enum':['clear_anomaly','no_visible_anomaly','uncertain']},
        subject={'type':'string'},before={'type':'string'},after={'type':'string'},reason={'type':'string'},normal_explanation={'type':'string'},
        evidence_frames={'type':'array','items':{'type':'integer','enum':indices},'minItems':2},
        timeline={'type':'array','minItems':2,'items':{'type':'object','properties':{'frame':{'type':'integer','enum':indices},'observation':{'type':'string'}},'required':['frame','observation'],'additionalProperties':False}})
    value = {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}
    return ev.extend_schema(value) if protocol == ev.PROTOCOL else value


def parse(text, lane, indices, protocol=None):
    """没有前后证据、跨路回答、越界帧都当执行错误，不偷偷当合格。"""
    text=text.strip()
    if text.startswith('```'):text='\n'.join(text.splitlines()[1:-1])
    obj=json.loads(text)
    if obj.get('lane')!=lane:raise ValueError('specialist_wrong_lane')
    if obj.get('status') not in {'clear_anomaly','no_visible_anomaly','uncertain'}:raise ValueError('specialist_invalid_status')
    for key in ('subject','before','after','reason','normal_explanation'):
        if not isinstance(obj.get(key),str) or not obj[key].strip():raise ValueError('specialist_missing_description')
    ids=obj.get('evidence_frames')
    if not isinstance(ids,list) or len(set(ids))<2 or any(type(i)is not int or i not in indices for i in ids):raise ValueError('specialist_invalid_evidence')
    timeline=obj.get('timeline')
    if not isinstance(timeline,list) or len(timeline)<2:raise ValueError('specialist_missing_timeline')
    for row in timeline:
        if type(row.get('frame'))is not int or row['frame'] not in indices or not isinstance(row.get('observation'),str) or not row['observation'].strip():raise ValueError('specialist_invalid_timeline')
    if any(a['frame']>=b['frame'] for a,b in zip(timeline,timeline[1:])):raise ValueError('specialist_unordered_timeline')
    if protocol == ev.PROTOCOL:ev.validate_fields(obj)
    return obj


@lru_cache(maxsize=256)
def encoded_frame(path, checksum, size):
    # 同一原帧五路重复使用；按内容哈希和尺寸缓存，只节省编码，不共享对话。
    return img_to_data_url(Path(path), size, 90)


def inspect_once(evidence, lane, folder, model, settings, independent=False, focus=None):
    """每次只发一条请求；共享工作流控制全局并发。原响应先保存再解析。"""
    if lane not in LANES:raise ValueError('unknown_badcase_lane')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    content=[{'type':'text','text':f'检查类型: {lane}。请依次比较以下帧。'}]
    if focus:
        content.append({'type':'text','text':'待核对的对象/区域，仅作定位，不提供上轮结论：'+str(focus)[:300]})
    for e in evidence:
        content.extend([{'type':'text','text':f"原帧 {e['frame']}，PTS {e['pts']:.6f} 秒"},
            {'type':'image_url','image_url':{'url':encoded_frame(str(e['path']),e.get('sha256',''),settings['max_image_side'])}}])
    protocol=settings.get('evidence_protocol')
    indices=[e['frame'] for e in evidence];system=prompt(lane,protocol)
    output_schema=schema(indices,protocol)
    if protocol == ev.PROTOCOL:
        # 服务端的约束解码不保证把 schema 告诉模型。显式给字段和枚举，
        # 避免模型想输出 true、约束却只允许 "yes" 时不断生成空白。
        content[0]['text']+='\n输出 JSON 的字段、类型和允许值如下；严格使用枚举字符串，不要猜测字段格式：'+json.dumps(output_schema,ensure_ascii=False,separators=(',',':'))
    if independent and protocol != ev.PROTOCOL:
        system += ('\n独立复查：请从画面中选一个变化最大的物体或区域，先逐帧比较是否原来就有。'
                   '如果原来该表面清晰可见且为空，之后出现物体，不要仅凭靠近或分辨率提升就判正常；'
                   '需要明确指出它之前存在的画面证据或具体遮挡。证据不足以区分时标 uncertain。'
                   '不要假定一定有异常，也不要根据任务名称判断。')
    elif independent:
        system += '\n这是独立的加密抽帧核对；异常和正常解释都需要画面证据。检查首帧、入画路径及遮挡，不能猜测远景中原来就有小物体。既不要默认有问题，也不要默认正常。'
    payload=dict(model=model['model'],messages=[{'role':'system','content':system},{'role':'user','content':content}],temperature=0,max_tokens=settings['max_tokens'],
        response_format={'type':'json_schema','json_schema':{'name':'badcase_'+lane,'strict':True,'schema':output_schema}})
    if model.get('reasoning_effort'):payload['reasoning_effort']=model['reasoning_effort']
    atomic_json(folder/'request.json',dict(lane=lane,prompt=system,evidence=evidence,model=model['model'],revision=model['revision'],
        max_image_side=settings['max_image_side'],max_tokens=settings['max_tokens'],payload_sha256=digest(payload),evidence_protocol=protocol,focus=focus,output_schema=output_schema))
    client=SharedModelClient({**model,'concurrency':1,'max_retries':1});started=time.monotonic()
    try:
        response=client.post(payload,dict(lane=lane,phase='specialist_check'))
        atomic_json(folder/'response.json',response)
        if response['choices'][0].get('finish_reason')=='length':raise ValueError('specialist_truncated_response')
        value=dict(execution='succeeded',judgment=parse(response['choices'][0]['message']['content'],lane,indices,protocol))
    except Exception as e:
        import re
        reason=str(e)
        value=dict(execution='failed',error=reason if re.fullmatch('[a-z0-9_]{1,100}',reason) else type(e).__name__)
    value.update(lane=lane,seconds=time.monotonic()-started,training_eligible=False,human_review='unreviewed')
    atomic_json(folder/'receipts.json',client.receipts);atomic_json(folder/'result.json',value)
    return value


def contradictory_observation(judgment):
    """模型称先空后出现，却给正常结论时转待看；只作保守提示，不判物理真值。"""
    import re
    if judgment.get('lane') != 'appearance' or judgment.get('status') != 'no_visible_anomaly':
        return False
    before = judgment.get('before', '') + ' ' + ' '.join(x.get('observation', '') for x in judgment.get('timeline', [])[:1])
    after = judgment.get('after', '') + ' ' + ' '.join(x.get('observation', '') for x in judgment.get('timeline', [])[1:])
    return bool(re.search(r'为空|空着|空无|不存在|未见|无任何|没有.{0,8}(物体|物件)', before)
                and re.search(r'表面出现|出现.{0,12}(物体|物件|斑块|小点)|从无到有|长出', after))


def combine(primary, recheck):
    """独立复查有明确异常则列异常；有疑点不能算未检出。保留每轮原结果。"""
    if primary['lane'] != recheck['lane']:
        raise ValueError('recheck_lane_mismatch')
    if 'clear_anomaly' in (primary['status'], recheck['status']):
        selected = primary if primary['status'] == 'clear_anomaly' else recheck
    elif 'uncertain' in (primary['status'], recheck['status']):
        selected = primary if primary['status'] == 'uncertain' else recheck
    elif contradictory_observation(primary) or contradictory_observation(recheck):
        selected = dict(primary, status='uncertain',
            reason='模型描述中前段为空、后段出现物体，却判定正常；需要人工核对是否原先存在或被遮挡。')
    else:
        selected = primary
    return dict(selected)


def inspect(evidence, lane, folder, model, settings, verification_evidence=None):
    """两次独立观察同一原帧，非独立模型投票；失败的复查不能变成正常。"""
    folder = Path(folder)
    first = inspect_once(evidence, lane, folder, model, settings)
    if settings.get('evidence_protocol') == ev.PROTOCOL:
        if first['execution'] != 'succeeded':return first
        raw=first['judgment'];gated=ev.evidence_gate(raw)
        result=dict(first,primary_judgment=raw,judgment=gated,verification_execution='not_needed')
        if gated['status'] == 'no_visible_anomaly' and lane not in settings.get('always_verify_lanes',[]):return result
        if not verification_evidence:
            return dict(result,execution='failed',error='verification_evidence_missing')
        second=inspect_once(verification_evidence,lane,folder/'recheck',model,settings,independent=True,focus=raw['subject'])
        result.update(verification_execution=second['execution'],recheck_seconds=second['seconds'],seconds=first['seconds']+second['seconds'])
        if second['execution'] != 'succeeded':
            return dict(result,execution='failed',error='independent_recheck_failed')
        result.update(recheck_judgment=second['judgment'],judgment=ev.combine_verified(raw,second['judgment']))
        return result
    if lane not in settings.get('independent_recheck_lanes', []):
        return first
    if first['execution'] != 'succeeded':
        return first
    second = inspect_once(evidence, lane, folder/'recheck', model, settings, independent=True)
    result = dict(first, primary_judgment=first['judgment'], recheck_execution=second['execution'],
                  recheck_seconds=second['seconds'], seconds=first['seconds']+second['seconds'])
    if second['execution'] != 'succeeded':
        result.update(execution='failed', error='independent_recheck_failed')
    else:
        result.update(recheck_judgment=second['judgment'], judgment=combine(first['judgment'], second['judgment']))
    return result

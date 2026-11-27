"""沿用人标类别查生成异常。类别命中、物理判断、剔除建议分别保存。

不接收人标答案或生成指令。没有看见不等于不存在；正常的门/车运动不误删。
不再要求两个回答一致才保留疑点；结构矛盾降为待确认，原回答始终留存。
"""
import json
import sys
from drone_pipeline.tasks.annotation.vlm_caption import visual_criteria as transport

VERSION = 'feedback-physical-v2'
PARSER_VERSION = 'feedback-references-v2'
LANES = {
    'presence': ('物体出现与消失', '先逐项检查原帧0中已有的实体，再跟踪后续。检查无人机、机身旋翼、其他物体及目标从无到有、无故消失、复制。普通入画、出画、遮挡解除要记录实际看到的路径。模型不能仅凭后面存在就说首帧存在，也不能把首帧已有无人机说成凭空出现。'),
    'motion': ('相对运动、形变与穿模', '分别观察相机和物体。地缝、桌脚接触点、门框、墙角是参照。门正常打开、车正常行驶仍可归入运动，但不是生成错误。重点找固定物体相对地面异常滑移、支撑关系破坏、局部形变、实体融入穿透、场景结构突然替换。缺少可见动力不能单独证明违规。画面平移不能当物体相对环境位移。'),
    'stability': ('鱼眼、模糊与其他画面问题', '检查稳定的镜头畸变与突然扭曲的区别，检查模糊是否伴随实体融合或穿透。自由原因覆盖抖动、纹理爬动、场景突然变化等。只有3段连续原帧；禁止把不同burst间省略的时间当跳变。普通鱼眼、模糊或真实相机抖动只算画质/镜头问题，不能直接叫违反物理。')
}
CODES = {
    'presence': ['unrelated_drone','unrelated_non_drone','target_sudden_appearance','__custom'],
    'motion': ['object_movement','viewpoint_clipping','blurry_video_clipping','__custom'],
    'stability': ['pronounced_fisheye','blurry_video_clipping','__custom']
}
PHENOMENA = ['entity_present','ordinary_motion','image_motion_only','spontaneous_appearance','spontaneous_disappearance',
             'fixed_object_drift','shape_change','solid_penetration','scene_discontinuity','optical_distortion','blur','camera_jitter','other']
SAFE_ONLY = {'entity_present','ordinary_motion','image_motion_only','optical_distortion','blur','camera_jitter'}


def prompt(lane):
    title, task = LANES[lane]
    return ('任务是筛掉生成画面本身不合理的视频，而不是检查它是否完成原指令。完全忽略不跟随指令、初始图像不对；不评价目标有没有选对、任务是否完成。\n'
        + title+'：'+task+'\n'
        '分类沿用人标：unrelated_drone=出现无关物体（无人机），unrelated_non_drone=出现无关物体（非无人机），'
        'object_movement=出现目标物体移动，target_sudden_appearance=突然生成目标物体，pronounced_fisheye=鱼眼视角明显，'
        'viewpoint_clipping=视角移动穿模，blurry_video_clipping=视频模糊穿模，__custom=自由填写原因。'
        '这里的“无关/目标”只是历史分类名称；没有指令和参考图时只记录实际实体，不猜是否相关。'
        '自由填写不要只写其他，要说明具体对象、变化、参照物和时间。\n'
        '先写事实，再选类别，最后判断 physical_status：明确不合理的生成变化选 anomaly；具体疑点但无法确认选 uncertain；'
        '只观察到正常现象选 no_visible_anomaly；鱼眼等单纯画质问题选 not_applicable。不要因谨慎把已观察到的异常抹掉，也不要靠“不可能/没有动力”空推。'
        '同一对象突然变形、生长、固定部分滑动、穿进实体等，应写出前后区别，即便最后任务完成也照样报。\n'
        '每条 findings 必须给 category、phenomenon、subject、reference、before、after、observation、normal_explanation、'
        'physical_status、first_frame_present、start_frame、end_frame、evidence_frames、custom_reason。normal_explanation 写可见依据；无法判别可写“未能确认”，不要编造正常解释。'
        'before/after 要具体描述同一对象及参照，不要复制结论。observation 与 phenomenon、summary 必须一致；若物体相对地面没动，不能标 fixed_object_drift。'
        'start_frame/end_frame 必须在 evidence_frames 中，first_frame_present=yes 必须给帧0。每项至少两帧；抖动需同一burst连续3帧。'
        'summary 用一整段中文。没有发现则 findings=[]。只输出规定的 JSON，不输出思考过程。')


def schema(lane, indices):
    frame={'type':'integer','enum':indices}
    p={k:{'type':'string'} for k in ['subject','reference','before','after','observation','normal_explanation','custom_reason']}
    p.update(category={'type':'string','enum':CODES[lane]},phenomenon={'type':'string','enum':PHENOMENA},
        first_frame_present={'type':'string','enum':['yes','no','uncertain']},start_frame=frame,end_frame=frame,
        evidence_frames={'type':'array','items':frame,'minItems':2,'maxItems':8},
        physical_status={'type':'string','enum':['anomaly','no_visible_anomaly','uncertain','not_applicable']})
    f=dict(lane={'type':'string','enum':[lane]},summary={'type':'string'},evidence_frames={'type':'array','items':frame,'minItems':2,'maxItems':10},
           findings={'type':'array','maxItems':6,'items':{'type':'object','properties':p,'required':list(p),'additionalProperties':False}})
    return {'type':'object','properties':f,'required':list(f),'additionalProperties':False}


def parse(text, lane, evidence):
    import jsonschema
    text=text.strip()
    if text.startswith('```'): text='\n'.join(text.splitlines()[1:-1])
    obj=json.loads(text);jsonschema.validate(obj,schema(lane,[e['frame'] for e in evidence]))
    if not obj['summary'].strip(): raise ValueError('empty_summary')
    for f in obj['findings']:
        # 两种引用字段都来自模型，Schema 已确保它们确实是输入帧。
        # 不要求模型把区间端点再抄一次；保留原数组，另存完整引用，不能发明新帧。
        refs=sorted(set(f['evidence_frames'])|{f['start_frame'],f['end_frame']})
        if len(refs)<2 or f['start_frame']>f['end_frame']:
            raise ValueError('invalid_evidence_interval')
        f['referenced_frames']=refs
        f['normalization_flags']=[] if set(refs)==set(f['evidence_frames']) else ['endpoint_references_collected']
        if not all(f[k].strip() for k in ['subject','reference','before','after','observation','normal_explanation']):
            raise ValueError('missing_observation_detail')
        if f['category']=='__custom' and not f['custom_reason'].strip():
            f['custom_reason']=f['observation']
            f['normalization_flags'].append('custom_reason_copied_from_model_observation')
        f['reported_physical_status']=f['physical_status'];f['gate_flags']=[]
        if f['first_frame_present']=='yes' and 0 not in refs:
            f['gate_flags'].append('first_frame_claim_without_frame_zero')
        if f['phenomenon']=='spontaneous_appearance' and f['first_frame_present']=='yes':
            f['gate_flags'].append('appearance_conflicts_with_first_frame_presence')
        if f['physical_status']=='anomaly' and f['phenomenon'] in SAFE_ONLY:
            f['gate_flags'].append('observation_alone_not_physical_violation')
        if f['phenomenon']=='camera_jitter':
            chosen=sorted((e for e in evidence if e['frame'] in refs),key=lambda e:e['frame'])
            if not any(a.get('burst') is not None and a.get('burst')==b.get('burst')==c.get('burst') and a['frame']+1==b['frame'] and b['frame']+1==c['frame'] for a,b,c in zip(chosen,chosen[1:],chosen[2:])):
                f['gate_flags'].append('jitter_without_consecutive_frames')
        if f['gate_flags']: f['physical_status']='uncertain'
    return obj


def inspect(evidence,lane,folder,model,settings):
    return transport.inspect(evidence,lane,folder,model,settings,protocol=sys.modules[__name__])

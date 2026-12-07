"""Binary admission policy over evidence-backed second-pass observations."""
import json
import re
from .prompt_video_screening import CHECKS, CATEGORIES

VERSION='dense-native-binary-v1'
SYSTEM="""独立复查一条生成导航视频。图像是按原PTS顺序提供的全部连续原帧，末尾若有固定裁剪图，仅用于放大同一位置。
先比较可见变化，再核对原指令和实际生成Prompt。旧疑点仅供定位，不是已知答案。没有人标或其他模型的结论。
逐项回答所列检查ID：clear表示证据支持通过；problem表示画面或要求明确不符；insufficient表示现有证据不足以放行；not_applicable只能用于确实无该要求。
明确的物体漂移、突然出现消失、形变、穿模、未交代的自行开门单独写原因。正常遮挡、视差、镜头畸变不能当实体变形。运动异常至少引用两张原帧。
引用原要求使用给出的条款ID，不编造原话。原始输入参考图缺失、距离速度或角度不可从画面验证时写明限制，不假装核实。
所有所列检查都要回答一次；other_visible_problem负责未列出的明显问题。每项给具体对象、参照、前后变化和依据，简短中文。
最终只给保留或剔除。任何明确问题或证据不足均不准入；证据不足不能描述为已经证实异常。只输出JSON，不使用工具。"""


def questions(calls):
    result={}
    for call in calls:
        for c in call['judgment']['checks']:
            if c['status']=='uncertain':
                result.setdefault(c['code'],[])
                if c['reason'] not in result[c['code']]:
                    result[c['code']].append(c['reason'])
    result['other_visible_problem']=['复核原疑点，并检查连续画面中其他明显变化。']
    return {key:value[:4] for key,value in result.items()}


def requirements(row):
    parts=[]
    for field in ('instruction','video_prompt'):
        for text in re.findall(r'[^。！？.!?\n]+[。！？.!?]*',row[field]):
            if text.strip():parts.append(dict(id=f'r{len(parts):03d}',field=field,text=text))
    return parts


def schema(frame_ids, question_ids, requirement_ids):
    obj=lambda p:dict(type='object',properties=p,required=list(p),additionalProperties=False)
    enum=lambda values:dict(type='string',enum=list(values))
    fields={k:dict(type='string') for k in ('subject','reference','before','after','reason')}
    fields.update(check=enum(question_ids),result=enum(['clear','problem','insufficient','not_applicable']),
                  category=enum(CATEGORIES),basis=enum(['visible_change','prompt_mismatch','image_quality','unexplained_action','insufficient_evidence','none']),
                  evidence_frames=dict(type='array',items=dict(type='integer',enum=list(frame_ids))),
                  requirement_ids=dict(type='array',items=enum(requirement_ids)))
    return obj(dict(summary=dict(type='string'),decision=enum(['retain','reject']),
                    checks=dict(type='array',items=obj(fields))))


def parse(value, frame_ids, question_ids, requirement_ids):
    import jsonschema
    if isinstance(value,str):
        value=value.strip()
        if value.startswith('```'):value='\n'.join(value.splitlines()[1:-1])
        value=json.loads(value)
    jsonschema.validate(value,schema(frame_ids,question_ids,requirement_ids))
    checks=value['checks']
    if sorted(c['check'] for c in checks)!=sorted(question_ids):raise ValueError('review_checks_missing_or_duplicate')
    if not value['summary'].strip():raise ValueError('empty_review_summary')
    for c in checks:
        if not c['reason'].strip():raise ValueError('review_reason_missing')
        if c['result']=='problem':
            if c['basis'] in {'none','insufficient_evidence'}:raise ValueError('problem_without_supported_basis')
            minimum=2 if c['basis'] in {'visible_change','unexplained_action'} else 1
            if len(set(c['evidence_frames']))<minimum:raise ValueError('review_evidence_missing')
            if c['basis']=='prompt_mismatch' and not c['requirement_ids']:raise ValueError('review_requirement_missing')
        if c['result']=='insufficient' and c['basis']!='insufficient_evidence':raise ValueError('unclear_basis_mismatch')
    problems=[c for c in checks if c['result']=='problem']
    insufficient=[c for c in checks if c['result']=='insufficient']
    if value['decision']=='reject' and not (problems or insufficient):raise ValueError('reject_without_ground')
    return dict(decision='reject' if problems or insufficient else 'retain',
                basis='model_reported_problem' if problems else 'evidence_insufficient' if insufficient else 'checked_clear',
                problems=problems,insufficient=insufficient,judgment=value)

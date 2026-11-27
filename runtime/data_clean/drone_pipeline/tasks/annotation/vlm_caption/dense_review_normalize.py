"""Recover malformed evidence-bearing answers without granting false clearance."""
import json

from . import dense_review as policy

strict_parse=policy.parse


def parse(value, frames, questions, requirements):
    """Prefer the strict contract; normalize only inspectable response structure."""
    import jsonschema
    try:
        return strict_parse(value,frames,questions,requirements)
    except (ValueError,jsonschema.ValidationError):
        pass
    if isinstance(value,str):
        value=value.strip()
        if value.startswith('```'):value='\n'.join(value.splitlines()[1:-1])
        value=json.loads(value)
    if not isinstance(value,dict) or not isinstance(value.get('checks'),list):
        raise ValueError('dense_answer_not_recoverable')
    order={'problem':3,'insufficient':2,'clear':1,'not_applicable':0}
    checks=[]
    for key in questions:
        candidates=[]
        for c in value['checks']:
            if not isinstance(c,dict) or c.get('check')!=key:continue
            c=dict(c)
            if c.get('result')=='insufficient':c['basis']='insufficient_evidence'
            try:
                strict_parse(dict(summary='核验单项',decision='retain',checks=[c]),frames,[key],requirements)
            except (ValueError,jsonschema.ValidationError):
                candidates.append(unclear(key,'模型给了判断，但证据或引用不完整。'))
            else:candidates.append(c)
        checks.append(max(candidates,key=lambda c:order[c['result']]) if candidates
                      else unclear(key,'本次模型回答未覆盖这项检查。'))
    if value.get('decision')=='reject' and not any(order[c['result']]>=2 for c in checks):
        n=questions.index('other_visible_problem') if 'other_visible_problem' in questions else 0
        checks[n]=unclear(questions[n],'模型给出剔除结论，但没有可核对的问题依据。')
    return strict_parse(dict(summary=value.get('summary') or '按原回答逐项核对',
                            decision='reject' if any(order[c['result']]>=2 for c in checks) else 'retain',
                            checks=checks),frames,questions,requirements)


def unclear(key,reason):
    return dict(check=key,result='insufficient',category='__custom',basis='insufficient_evidence',
                evidence_frames=[],requirement_ids=[],subject='',reference='',before='',after='',reason=reason)

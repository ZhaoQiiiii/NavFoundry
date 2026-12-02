"""物理异常的证据约束。结构校验不等于物理真值，冲突保留待复核。"""
PROTOCOL = 'visibility-evidence-v4'
VISIBILITY = ['clear', 'small_or_blurred', 'occluded', 'out_of_view', 'uncertain']

GUIDE = '''
这次只找视频里有清楚前后证据的生成错误，不负责证明视频符合所有物理定律。
先从首帧及早期帧找同一个对象，再看疑似变化处。远处很小、颜色接近背景、被遮挡、移出画面，都不能写成“原来没有”。
先描述物体与周围参照的位置，再作判断。连续由远及近、转弯后显露、正常飞入/飞出，不是凭空出现/消失。
不得把画面上两个轮廓重叠直接当实体穿透；没有尺寸和深度依据时，不推断缝隙无法通行。
如果“正常解释”能具体指出原来可见的物体、遮挡边缘或入画/出画路径，normal_explanation_status 应为 supported，不应再输出 clear_anomaly。
反过来，“靠近后才看清”也必须有证据：如果早期画面看不清，不能编造一个原先存在的小白点。也不能因为物体后面持续存在，就反推它最开始已存在。
若同一表面此前清楚、为空，后面物体从纹理长成实体，不能靠“相机靠近”直接解释；需要看到真实的飞入路径、遮挡解除或早期已存在的证据。没有就留疑点，明确可见不合理生长才报异常。
如果看到了异常嫌疑但无法排除正常解释，输出 uncertain。若没有具体疑点则输出 no_visible_anomaly，不因为缺三维真值而一律待定。
visibility_before / visibility_after 指所讨论区域或对象是否看得清；空表面清楚可见也可为 clear。same_subject 指前后是否确为同一对象或同一物理区域。
physical_change_visible 只指已经看到不合理变化，不指“有可能”；counterevidence 写具体的正常解释证据或为什么排除它，不能只写“无”。
presence_before / presence_after 填所查对象在前后是 present、absent、unresolved；不涉及出现消失时可用 not_applicable。normal_mechanism 填正常解释类型；normal_cause_observed 只有在实际帧里看到这条解释的证据时才为 true，不能仅凭猜测。
每个描述字段只写一句，timeline 选 3–6 个关键时刻，evidence_frames 最多 6 个；只输出 JSON，不输出思考过程。结论必须和这些证据字段一致。
'''


def extend_schema(value):
    fields = value['properties']
    fields.update(visibility_before={'type': 'string', 'enum': VISIBILITY},
                  visibility_after={'type': 'string', 'enum': VISIBILITY},
                  same_subject={'type': 'string', 'enum': ['yes', 'no', 'uncertain']},
                  normal_explanation_status={'type': 'string', 'enum': ['supported', 'ruled_out', 'uncertain']},
                  physical_change_visible={'type': 'boolean'}, counterevidence={'type': 'string'},
                  presence_before={'type':'string','enum':['present','absent','unresolved','not_applicable']},
                  presence_after={'type':'string','enum':['present','absent','unresolved','not_applicable']},
                  normal_mechanism={'type':'string','enum':['already_visible','occlusion','frame_entry_exit','perspective','no_change','unknown']},
                  normal_cause_observed={'type':'boolean'})
    fields['evidence_frames']['maxItems']=6
    fields['timeline']['maxItems']=6
    value['required'] = list(fields)
    return value


def validate_fields(value):
    for name in ('visibility_before', 'visibility_after'):
        if value.get(name) not in VISIBILITY:
            raise ValueError('specialist_invalid_visibility')
    if value.get('same_subject') not in {'yes', 'no', 'uncertain'}:
        raise ValueError('specialist_invalid_subject_match')
    if value.get('normal_explanation_status') not in {'supported', 'ruled_out', 'uncertain'}:
        raise ValueError('specialist_invalid_normal_explanation')
    if type(value.get('physical_change_visible')) is not bool:
        raise ValueError('specialist_invalid_physical_flag')
    if not isinstance(value.get('counterevidence'), str) or not value['counterevidence'].strip():
        raise ValueError('specialist_missing_counterevidence')
    if any(value.get(k) not in {'present','absent','unresolved','not_applicable'} for k in ('presence_before','presence_after')):
        raise ValueError('specialist_invalid_presence')
    if value.get('normal_mechanism') not in {'already_visible','occlusion','frame_entry_exit','perspective','no_change','unknown'} or type(value.get('normal_cause_observed')) is not bool:
        raise ValueError('specialist_invalid_cause')


def evidence_gate(raw):
    """只降级互相矛盾的字段，不用关键词把模型错误改造成物理真值。"""
    validate_fields(raw)
    value = dict(raw, reported_status=raw['status'], gate_flags=[])
    if raw['status'] == 'clear_anomaly':
        checks = {'before_not_clear': raw['visibility_before'] == 'clear',
                  'after_not_clear': raw['visibility_after'] == 'clear',
                  'subject_not_matched': raw['same_subject'] == 'yes',
                  'normal_explanation_not_ruled_out': raw['normal_explanation_status'] == 'ruled_out',
                  'no_visible_physical_change': raw['physical_change_visible']}
        value['gate_flags'] = [key for key, passed in checks.items() if not passed]
        if value['gate_flags']:
            value['status'] = 'uncertain'
    elif raw['status'] == 'no_visible_anomaly' and raw['physical_change_visible']:
        value.update(status='uncertain', gate_flags=['normal_status_conflicts_with_visible_change'])
    if raw['status']=='no_visible_anomaly' and raw['lane'] in {'appearance','deformation'}:
        if raw['normal_explanation_status']=='supported' and not raw['normal_cause_observed']:
            value.update(status='uncertain',gate_flags=value['gate_flags']+['normal_cause_not_observed'])
        appeared=raw['presence_before'] in {'absent','unresolved'} and raw['presence_after']=='present'
        disappeared=raw['presence_before']=='present' and raw['presence_after'] in {'absent','unresolved'}
        if (appeared or disappeared) and not (raw['normal_cause_observed'] and raw['normal_mechanism'] in {'occlusion','frame_entry_exit'}):
            value.update(status='uncertain',gate_flags=value['gate_flags']+['presence_change_without_observed_cause'])
    return value


def combine_verified(primary, verification):
    """两轮都满足证据条件才报明确异常。分歧不能用 OR 放大成异常。"""
    if primary['lane'] != verification['lane']:
        raise ValueError('recheck_lane_mismatch')
    a, b = evidence_gate(primary), evidence_gate(verification)
    if a['status'] == b['status'] and a['status'] in {'clear_anomaly', 'no_visible_anomaly'}:
        return dict(b, decision_basis='two_observations_agree')
    return dict(b, status='uncertain', decision_basis='disagreement_or_incomplete_evidence',
                reason='两次观察有分歧或证据条件不足，暂不判明确异常。复查意见：' + b['reason'])

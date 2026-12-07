"""Opt-in, deterministic human-readable wire identities for NEW batches only.

Manifest version IDs stay canonical. Wire names retain the full identity suffix;
they are not reconstructed from UI labels or semantic quality decisions.
"""
import re
import copy
import hashlib

LABELS = {
    'source': '00-原视频与配套文件',
    'register': '01-文件登记与哈希',
    'quality': '02-完整解码与画质检查',
    'duplicates': '03-精确重复与近重复候选',
    'analysis': '04-镜头候选与分析窗口',
    'source_pose': '05-源轨迹与帧时间对齐',
    'vipe': '06-轨迹估计适用性检查',
    'qwen': '07-视频观察与参考比对',
    'semantic_gate': '08-语义冲突与证据检查',
    'segments': '09-标注后切片与逐帧映射',
    'review': '10-冻结复核包-待人工确认',
    'publish': '10-冻结复核包',
    'workflow': '全流程-接入到复核包',
    'human_review': '人工复核-追加记录',
}

# One display vocabulary across batches, models and review screens. These are
# labels, NOT storage identities. Never edit immutable events to rename a card.
DISPLAY_STAGES = {
    'register': '接入登记',
    'quality': '预处理 · 画质检查',
    'duplicates': '预处理 · 重复检测',
    'analysis': '预处理 · 镜头检测与分析范围划分',
    'source_pose': '时空对齐 · 来源轨迹对齐',
    'vipe': '时空对齐 · 相机轨迹估计',
    'qwen': '标注 · 内容描述与指令比对',
    'semantic_gate': '标注 · 语义一致性检查',
    'segments': '切分 · 视频片段导出',
    'publish': '复核发布 · 冻结复核包',
}
DISPLAY_ARTIFACTS = {
    'source': '原始视频与配套文件', 'register': '文件登记清单',
    'quality': '画质检查报告', 'duplicates': '重复候选清单',
    'analysis': '镜头候选与分析范围清单', 'source_pose': '来源轨迹与帧映射',
    'vipe': '轨迹估计记录', 'qwen': '内容标注结果',
    'semantic_gate': '语义一致性检查结果', 'segments': '视频片段与来源映射',
    'publish': '冻结复核包', 'review': '冻结复核包',
}


def sample_label(row):
    """Source plus stable source ID prefix; never infer a scene from a filename.

    The prefix is a navigation aid only; full IDs remain URL / manifest keys.
    In particular, do not give a sample a new number when a batch is reordered.
    """
    sid = row['sample_id']
    explicit=row.get('source',{}).get('display_name')
    if isinstance(explicit,str) and explicit.strip():
        return explicit[:100]
    if row.get('source', {}).get('kind') == 'spatialvid':
        source_id = sid.removeprefix('spatialvid_')
        return 'SpatialVID · 视频 ' + source_id[:8]
    known = {'bypassing_objects': '绕过物体', 'moving_forward': '前进',
             'horizontal_translation': '水平横移'}
    for prefix, title in known.items():
        if sid.startswith(prefix + '_'):
            return title + ' · ' + sid[len(prefix) + 1:][:8]
    return sid  # Unknown sources retain their real identity, not a guessed label.


def readable(config):
    return config.get('lineage_naming') in {'zh_v1','zh_v2'}


def wire_stage_label(config, key):
    label=LABELS[key]
    if config.get('lineage_naming')=='zh_v2' and key=='vipe' and any(s['kind']!='spatialvid' for s in config.get('inputs',[])):
        return '06-相机轨迹估计-'+{'pi3x':'Pi3X','pi3':'Pi3','vipe':'ViPE'}.get(config.get('trajectory',{}).get('backend','vipe'),'未指定')
    return label


def wire_namespace(namespace):
    """Marquez 0.50 accepts Unicode names, but namespaces must be ASCII."""
    if re.fullmatch(r'[a-zA-Z0-9_@+\-:=;/.]{1,1024}', namespace):
        return namespace
    stem=re.sub(r'[^a-zA-Z0-9_@+\-:=;/.]+','_',namespace)[:80].strip('_') or 'namespace'
    return stem+'_'+hashlib.sha256(namespace.encode()).hexdigest()[:12]


def wire_event(event):
    """Transport envelope only: never edit the immutable stored source event."""
    result=copy.deepcopy(event)
    objects=[result['job']]+result.get('inputs',[])+result.get('outputs',[])
    parent=result['run'].get('facets',{}).get('parent',{}).get('job')
    if parent:objects.append(parent)
    for obj in objects:obj['namespace']=wire_namespace(obj['namespace'])
    return result


def dataset_name(config, canonical):
    if not readable(config):
        return canonical
    for key in sorted(LABELS, key=len, reverse=True):
        match = re.fullmatch(re.escape(key) + r'_([a-f0-9]{32,64})', canonical)
        if match:
            return wire_stage_label(config,key) + '__' + match[1]
    return canonical  # Includes already named IDs and upstream handoff IDs.


def job_name(config, stage):
    if not readable(config):
        suffix = 'camera_pose_' + config.get('trajectory', {}).get('backend', 'vipe') if stage == 'vipe' else stage
        return 'video_curation.' + suffix
    label = wire_stage_label(config,stage) if stage in LABELS else stage
    if stage == 'qwen':
        model = config.get('qwen', {}).get('model', '')
        name = 'DeepSeek1017' if model == 'deepseek-v4.1-flash-1017-h20' else model.replace('/', '-')
        label += '-' + (name or '模型未指定')
    if stage == 'vipe' and config.get('inputs') and all(s['kind'] == 'spatialvid' for s in config['inputs']):
        label += '-未重新估计'
    return label

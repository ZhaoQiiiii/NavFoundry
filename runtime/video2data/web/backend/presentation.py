"""Read-only, evidence-derived names and statuses; never rewrite frozen IDs."""
from urllib.parse import urlsplit
from pathlib import Path

from video2data.workflows.web_video_to_dataset.stages import STAGES
from video2data.common.lineage.naming import (dataset_name, wire_namespace, DISPLAY_STAGES,
                                   DISPLAY_ARTIFACTS, sample_label)


def model_name(name):
    return 'DeepSeek1017' if name == 'deepseek-v4.1-flash-1017-h20' else name or '模型未记录'


def model_label(model):
    mode = model.get('mode')
    host = urlsplit(model.get('endpoint', '')).hostname
    location = ('共享接口' if mode == 'shared' else 'H20 本地服务'
                if host in {'127.0.0.1', 'localhost', '::1'} else '部署位置未记录')
    return model_name(model.get('model')) + ' · ' + location


def aggregate(states):
    if not states:
        return 'not_executed'
    if all(s == 'not_applicable' for s in states):
        return 'not_applicable'
    relevant = [s for s in states if s != 'not_applicable']
    if all(s == 'succeeded' for s in relevant):
        return 'succeeded'
    if all(s == relevant[0] for s in relevant):
        return relevant[0]
    return 'partial'


STATUS = {'succeeded': '已执行', 'not_applicable': '不适用 · 未执行模型',
          'not_executed': '未执行', 'blocked': '阻塞 · 未完成', 'failed': '执行失败',
          'running': '运行中', 'partial': '部分完成', 'pending': '待人工复核'}
METHODS = {
    'register': 'SHA-256 / 只读登记（无模型）',
    'quality': 'FFmpeg + OpenCV 规则质检（无模型）',
    'duplicates': 'SHA-256 + DCT pHash（无模型）',
    'analysis': 'PySceneDetect ContentDetector + PTS（无大模型）',
    'source_pose': '来源 Pose / 内参 / 帧索引校验（无模型推理）',
    'semantic_gate': '语义冲突与证据规则（不再次调用模型）',
    'segments': 'FFmpeg trim / setpts / libx264（无模型）',
    'publish': '清单 / 哈希 / 固定版本（无模型）',
}


def presentation(manifest, rows, history, benchmark, config, duplicates):
    """Per-stage sample wall time is measured, not divided from batch totals."""
    records = benchmark.get('detailed_timing', {}).get('records', [])
    by_id = {r['id']: r for r in records}
    times = {}
    for r in records:
        if r.get('kind') != 'sample':
            continue
        parent = by_id.get(r.get('parent_id')); seen = set()
        while parent and parent.get('kind') != 'stage' and parent['id'] not in seen:
            seen.add(parent['id']); parent = by_id.get(parent.get('parent_id'))
        if parent:
            stage = parent['labels'].get('name') or parent['labels'].get('name_key')
            key = (r['labels'].get('sample_id'), stage)
            times[key] = times.get(key, 0) + r['seconds']
    stage_seconds = {s['stage']: s['wall_seconds'] for s in benchmark['stages']}
    models = [r.get('model', {}) for row in rows for r in row.get('qwen', {}).get('results', [])]
    names = sorted({model_label(m) for m in models})
    model_summary = ' / '.join(names) or '尚无实际模型调用记录'
    configured = config.get('qwen', {})

    def stage_view(key, subset, per_sample=False):
        h = next((s for s in history if s['stage'] == key), {})
        items = [r.get(key, {}) for r in subset]
        states = [i.get('execution', 'not_executed') for i in items]
        if key == 'duplicates':
            states = [duplicates.get('execution', h.get('execution', 'not_executed'))]
        if key == 'publish':
            states = [h.get('execution', 'not_executed')]
        state = aggregate(states)
        title, input_, work, output = STAGES.get(key, (key, '', '', ''))
        method = METHODS.get(key, '未记录')
        if key == 'qwen':
            ms = [x.get('model', {}) for r in subset for x in r.get('qwen', {}).get('results', [])]
            method = ' / '.join(sorted({model_label(m) for m in ms})) or ('配置：' + model_label(configured) + '；无调用记录')
            title = '内容标注 · ' + ' / '.join(sorted({model_name(m.get('model')) for m in ms})) if ms else '内容标注 · 未执行'
            input_ = '源视频抽帧 + 来源 Caption + 有效轨迹摘要' if all(r['source']['kind'] == 'spatialvid' for r in subset) else '源视频抽帧 + 参考描述 / 指令 + 有效轨迹摘要'
            work = '先独立观察画面，再比对参考；保存原始响应与证据帧'
            output = '描述、原始判断与证据；不是人工通过'
            if configured.get('visual_audit',{}).get('enabled'):
                work = '独立描述 → 全段抽帧检查 → 结尾与疑点附近加密检查 → 核对原指令和生成要求'
                output = '完整 Caption、画面疑点、逐项任务判断、证据帧及每次调用耗时；待人工确认'
        if key == 'source_pose':
            title = '时空对齐 · 导入来源轨迹'
            input_ = '来源位姿、内参及对应帧号（若有）'
            work = '校验位姿、内参数量与矩阵；按原帧号关联 PTS，不补造缺失轨迹'
            if state == 'not_applicable':
                method = '来源格式适配检查（无模型）'
                input_ = '输入视频的配套文件与来源类型'
                work = '检查来源轨迹能否导入；本批未导入，原因保存在样本记录'
                output = '适用性记录；没有已导入轨迹'
        if key == 'vipe':
            title = '轨迹重新估计'
            backend = config.get('trajectory', {}).get('backend', 'vipe')
            method = {'vipe': 'ViPE', 'pi3': 'Pi3', 'pi3x': 'Pi3X'}.get(backend, backend)
            if state == 'not_applicable':
                title = '轨迹适用性检查 · 未重新估计'
                method += ' · 本批未调用'
                work = '已检查适用性：使用来源轨迹，不重新估计'
                output = '适用性记录；没有新估计轨迹'
        if key == 'analysis':
            detectors=sorted({r.get('analysis',{}).get('detector','未记录') for r in subset})
            method=' / '.join(detectors)+' + PTS（无大模型）'
            title = '预处理 · 镜头检测与分析范围划分'
            input_ = '源视频、逐帧时间（PTS）及质检结果'
            work = '找镜头切换候选，按配置结合时间断点和时长上限划定分析范围'
            output = '起止帧和时间；这里只划范围，不导出切片。事件切分还没做'
        if key == 'semantic_gate':
            input_ = '独立描述、参考比对结果与证据帧'
        if key == 'segments':
            title = '标注后切分 · 导出片段'
            limit = config.get('parameters', {}).get('max_seconds')
            work = '按已标注范围导出视频，关联轨迹和 Caption'
            if limit is not None:
                work += f'；本批分析范围上限 {limit:g} 秒，不是固定切片时长'
        if key == 'publish':
            title = '冻结 review 版本'
            output = '固定文件清单和复核包；人工复核、训练准入独立记录'
        # Model, algorithm and execution state have their own fields. The same
        # operation keeps the same primary name across Qwen/DeepSeek and retries.
        title = DISPLAY_STAGES.get(key, title)
        sample = subset[0]['sample_id'] if per_sample else None
        seconds = times.get((sample, key)) if sample else stage_seconds.get(key)
        scope = '本样本' if sample and seconds is not None else '本批合计'
        if seconds is None:
            seconds = stage_seconds.get(key)
        status_label = STATUS.get(state, state)
        if key == 'vipe' and state == 'not_applicable':
            status_label = '未重新估计 · 仅适用性检查'
        return dict(key=key, title=title, input=input_, work=work, output=output, method=method,
                    execution=state, status_label=status_label, seconds=seconds, time_scope=scope,
                    timing_note='仅适用性检查耗时，非模型推理' if key == 'vipe' and state == 'not_applicable' else '',
                    run_id=h.get('run_id'), inputs=[dataset_name(config,n) for n in h.get('contract', {}).get('inputs', [h['input_dataset']] if h.get('input_dataset') else [])],
                    outputs=[dataset_name(config,n) for n in h.get('contract', {}).get('outputs', [h['output_dataset']] if h.get('output_dataset') else [])],
                    recorded_execution=h.get('execution'), legacy_key=key)

    keys = list(dict.fromkeys(s['stage'] for s in history))
    stages = [stage_view(k, rows) for k in keys]
    datasets = {name: DISPLAY_ARTIFACTS.get(s['key'], '处理产物')
                for s in stages for name in s['outputs']}
    for s in stages:
        for name in s['inputs']:
            datasets.setdefault(name, DISPLAY_ARTIFACTS['source'])
    labels = {r['sample_id']: sample_label(r) for r in rows}
    for index,row in enumerate(rows,1):
        src=row['source'];kind=src.get('kind');sid=row['sample_id']
        if src.get('source_kind')=='native_image_sequence_rendered_for_review':
            family={'tartanair_v2':'TartanAir','auair':'AU-AIR'}.get(kind,kind)
            labels[sid]=f"{family} · 序列 {index:02d} · {src.get('source_episode','来源未记录')}"
        elif kind=='sekai_game_drone':
            labels[sid]=f"Sekai 游戏航拍 {index:02d} · {src.get('source_clip_id',sid)}"
        elif kind=='internal_t2v':
            source_path=Path(src.get('path',''))
            labels[sid]=f"生成视频 {index:02d} · {source_path.parent.parent.name} / {source_path.parent.name}"

    # Disambiguate a rare short-prefix collision without changing the real key.
    for sid, label in list(labels.items()):
        if list(labels.values()).count(label) > 1:
            for other in [k for k, value in labels.items() if value == label]:
                labels[other] = label + ' [' + other + ']'
    families = {'spatialvid':'SpatialVID', 'sekai_game_drone':'Sekai 游戏航拍', 'internal_t2v':'内部生成视频'}
    kinds = {r['source'].get('kind') for r in rows}
    family = families.get(next(iter(kinds)), '视频数据') if len(kinds)==1 else '视频数据'
    return dict(schema_version='presentation-2', naming_version='display-1', batch_title=family+' · 清洗与复核',
                sample_labels=labels, dataset_labels=datasets,
                namespace=wire_namespace(manifest['namespace']), logical_namespace=manifest['namespace'], run_id=manifest['run_id'],
                dataset_version=manifest['dataset_version'], lineage_dataset=dataset_name(config,manifest['dataset_version']), model_summary=model_summary,
                model_ids=sorted({m.get('model') for m in models if m.get('model')}),
                stages=stages,
                samples={r['sample_id']: {k: stage_view(k, [r], per_sample=True) for k in keys} for r in rows},
                human_reviewed=manifest.get('human_reviewed', 0), training_eligible=manifest.get('training_eligible', False),
                note='中文显示名来自本批冻结结果和执行合同；原始 Dataset / Run / 事件 / Manifest 标识不变。')

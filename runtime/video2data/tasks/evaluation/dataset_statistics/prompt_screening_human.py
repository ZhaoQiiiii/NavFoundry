"""本轮严格筛查与原始人标的只读比较，恢复全部类别，不改历史判定。"""
from collections import Counter
from pathlib import Path

from video2data.common.storage.local import sha256
from .human_feedback_comparison import read_feedback, unique_rows


STATES = {'reject', 'review', 'retain_candidate'}


def prediction(row):
    # 单路已经发现疑点也保留，但不能把尚未完整检查的样本记成判对。
    if row.get('execution') != 'succeeded':
        return 'unfinished'
    if row.get('status') not in STATES:
        raise ValueError('unknown_completed_prediction')
    return row['status']


def execution_note(spec, state, index):
    """展示实际运行阶段，避免把旧配置里的“正在跑”当作当前状态。"""
    if (spec.get('note') or '').startswith('阻塞'):
        return spec['note']
    completed=index.get('completed',0)
    status=state.get('status')
    if status=='waiting_regression_review':
        return str(completed)+'条开发对照已返回，尚未扩到全量'
    if status in {'running','draining'}:
        return '运行记录：'+('收尾中' if status=='draining' else '处理中')+'，已完整处理'+str(completed)+'/360'
    if status=='partial':
        return '自动运行已结束，'+str(360-completed)+'条未完整通过'
    if status=='completed':
        return '360条已返回；工程验收'+('通过' if state.get('verification_passed') else '尚未通过或未执行')
    return '运行记录：'+str(status or '未启动')


def outcome(human, model):
    if model == 'unfinished' or human not in {'ok', 'problem'}:
        return 'unfinished'
    return {
        ('problem', 'reject'): 'tp', ('ok', 'retain_candidate'): 'tn',
        ('ok', 'reject'): 'fp', ('problem', 'retain_candidate'): 'fn',
        ('problem', 'review'): 'up', ('ok', 'review'): 'un',
    }[human, model]


def metrics(rows, version, ids=None):
    selected = [r for r in rows if ids is None or r['sample_id'] in ids]
    counts = Counter(outcome(r['human']['status'], r['versions'][version]['state']) for r in selected)
    completed = sum(counts[k] for k in ['tp', 'tn', 'fp', 'fn', 'up', 'un'])
    correct = counts['tp'] + counts['tn']
    positive = counts['tp'] + counts['fn'] + counts['up']
    negative = counts['tn'] + counts['fp'] + counts['un']
    ratio = lambda a, b: a / b if b else None
    return dict(total=len(selected), completed=completed, counts=dict(counts),
                correct=correct, positive=positive, negative=negative,
                pending=counts['up'] + counts['un'],
                agreement=ratio(correct, completed),
                decided_agreement=ratio(correct, correct + counts['fp'] + counts['fn']),
                decision_coverage=ratio(correct + counts['fp'] + counts['fn'], completed),
                recall=ratio(counts['tp'], positive),
                recall_with_review=ratio(counts['tp'] + counts['up'], positive),
                flagged_agreement=ratio(counts['tp'], counts['tp'] + counts['fp']),
                normal_disagreement=ratio(counts['fp'], negative),
                all_normal_baseline=ratio(negative, completed))


def compare(human, statistics, runs):
    """runs 包含已读快照，测试可直接传入小数据；不执行文件写入和模型调用。"""
    for key, value in statistics.items():
        if human.get(key) != value:
            raise ValueError('human_html_statistics_disagree:' + key)
    people = unique_rows(human['videos'])
    if len(people) != human['total']:
        raise ValueError('human_total_mismatch')
    if dict(Counter(r['status'] for r in people.values())) != {k: v for k, v in human['statuses'].items() if v}:
        raise ValueError('human_status_totals_mismatch')
    if any(r['status'] == 'ok' and (r.get('issue_types') or r.get('custom_reason')) for r in people.values()):
        raise ValueError('conflicting_human_normal_label')
    versions, sources, predictions = [], {}, {}
    for run in runs:
        key = run['id']
        if key in predictions:
            raise ValueError('duplicate_version')
        original = unique_rows(run['sources'])
        model = unique_rows(run['index']['rows'])
        if set(original) != set(people) or set(model) != set(people):
            raise ValueError('sample_population_mismatch:' + key)
        predictions[key] = {}
        for sid, source in original.items():
            if Path(source['source_video']).name != Path(people[sid]['video_path']).name:
                raise ValueError('human_video_filename_mismatch:' + sid)
            identity = (source['source_sha256'], source['prompt_sha256'])
            if model[sid].get('source_sha256') != identity[0]:
                raise ValueError('index_source_hash_mismatch:' + sid)
            if sid in sources and sources[sid]['identity'] != identity:
                raise ValueError('cross_version_source_or_prompt_mismatch:' + sid)
            sources[sid] = dict(identity=identity, source=source)
            row = model[sid]
            predictions[key][sid] = dict(state=prediction(row),
                execution=row.get('execution'), successful_calls=row.get('successful_calls', 0),
                expected_calls=row.get('expected_calls'), failed_calls=row.get('failed_calls', 0),
                partial_status=row.get('status') if row.get('execution') != 'succeeded' else None,
                finding_count=len(row.get('findings', [])),
                issue_codes=sorted({f['category'] for f in row.get('findings', []) if f.get('severity') == 'problem'}),
                reason_preview=[f.get('reason', '')[:180] for f in row.get('findings', [])[:3]],
                detail_url='live_human_details/' + key + '/' + sid + '.json')
        version = {k: run.get(k) for k in ['id', 'title', 'lane', 'model', 'note', 'native', 'root_group']}
        version['comparison_eligible'] = run.get('comparison_eligible', True)
        versions.append(version)
    rows = []
    development = set().union(*(set(run.get('development', [])) for run in runs))
    for sid, person in people.items():
        rows.append(dict(sample_id=sid, human=person,
                         source_sha256=sources[sid]['identity'][0],
                         prompt_sha256=sources[sid]['identity'][1],
                         video_url='media/' + Path(sources[sid]['source']['source_video']).name,
                         development=sid in development,
                         versions={key: pred[sid] for key, pred in predictions.items()}))
    native = [v['id'] for v in versions if v.get('native')]
    common = {r['sample_id'] for r in rows if native and all(r['versions'][key]['state'] != 'unfinished' for key in native)}
    participating = [v['id'] for v in versions if v['comparison_eligible']]
    common_all = {r['sample_id'] for r in rows if participating and all(
        r['versions'][key]['state'] != 'unfinished' for key in participating)}
    scopes = {'all': {r['sample_id'] for r in rows}, 'common': common,
              'common_all': common_all, 'development': development}
    for version in versions:
        version['metrics'] = {key: metrics(rows, version['id'], ids) for key, ids in scopes.items()}
    return dict(schema_version='prompt-video-human-comparison-v1',
                total=len(rows), human_statuses=human['statuses'],
                human_reviewer=human.get('reviewer'), human_exported_at=human.get('exported_at'),
                human_reasons=human['reasons'], excluded_human_reasons=[],
                versions=versions, rows=rows, common_native_ids=sorted(common),
                common_model_ids=participating, common_all_ids=sorted(common_all),
                development_ids=sorted(development),
                identity=dict(sample_id_and_filename_matches=len(rows),
                              cross_version_video_and_prompt_hash_matches=len(rows),
                              human_video_hash_available=False),
                definitions=dict(
                    agreement='(人标问题且模型报问题 + 人标正常且模型未检出) / 完整检查且有人标的样本；待确认不计判对。',
                    recall='人标有问题且模型明确报问题 / 已完整检查的人标问题；待确认另列。',
                    flagged_agreement='模型明确报问题且人标也有问题 / 模型明确报问题。',
                    labels='问题命中是视频级一致，不代表对象、时段和原因都判断正确。',
                    truth='这是与历史人标的一致率，不能据此认定新发现是误报或证明视频物理正确。',
                    population='各版进度及开发样本选择不同；新旧Luna/Terra选四组共同完成，跨模型选六组共同完成。都含开发样例，不能外推全量。'))


def load(config):
    """核对控制来源的原始文件；不读取旧排除版 human.json。"""
    import json
    import hashlib
    human = read_feedback(config['human_html'])
    stats = json.loads(Path(config['human_statistics']).read_text())
    runs, provenance = [], []
    for spec in config['runs']:
        root = Path(spec['root'])
        input_path = root / 'input.jsonl'; frozen = json.loads((root / 'FROZEN.json').read_text())
        if frozen.get('input_sha256') and frozen['input_sha256'] != sha256(input_path):
            raise ValueError('frozen_input_changed')
        index_path = root / 'models' / spec['lane'] / 'index.json'
        index_bytes = index_path.read_bytes()
        index = json.loads(index_bytes)
        split = root / 'split.json'
        state_path=root/'models'/spec['lane']/'execution.json'
        state=json.loads(state_path.read_text()) if state_path.exists() else {}
        run_spec=dict(spec,note=execution_note(spec,state,index))
        runs.append(dict(run_spec, sources=[json.loads(line) for line in input_path.read_text().splitlines()],
                         index=index, development=json.loads(split.read_text()).get('development', []) if split.exists() else []))
        provenance.append(dict(id=spec['id'], input_sha256=sha256(input_path),
                               index_sha256=hashlib.sha256(index_bytes).hexdigest(),
                               protocol_sha256=frozen.get('protocol_sha256')))
    result = compare(human, stats, runs)
    result['sources'] = dict(human_html_sha256=sha256(config['human_html']),
                             human_statistics_sha256=sha256(config['human_statistics']),
                             versions=provenance)
    return result, runs

"""五路检查的只读视图。只读计划中登记的目录，不接受任意服务器路径。"""
from pathlib import Path
from common.storage.local import read_json, safe_child, sha256
from web.backend.visual_audit import load_visual_audit
from .resources import page_path

ROUTES = {'/specialists', '/api/badcase-specialists', '/specialists-media', '/specialists-video'}


def payload(root, sample=None):
    root = Path(root)
    index = read_json(root / 'index.json')
    result = {k: v for k, v in index.items() if k != 'rows'}
    # 复查失败时仍可能留有首轮判断，失败数必须按执行状态统计。
    result['failed_calls'] = sum(v.get('execution') == 'failed' for row in index['rows'] for v in row.get('lanes', {}).values())
    # 列表只带概要；选中某条后再载入五份回答和证据，避免全批回答反复传输。
    result['rows'] = [{k: row[k] for k in ('sample_id', 'task', 'dataset', 'status', 'all_checks_complete', 'abnormal_lanes')} for row in index['rows']]
    result['execution'] = read_json(root/'execution.json') if (root/'execution.json').exists() else {'status': 'not_started'}
    result['verification'] = read_json(root/'verification.json') if (root/'verification.json').exists() else None
    result['scheduler'] = read_json(root/'scheduler.json') if (root/'scheduler.json').exists() else None
    result['visual_review_summary'], visual_reviews = load_visual_audit(root, index['rows'])
    for item in result['rows']:
        review = visual_reviews.get(item['sample_id'])
        if review:
            item['visual_review'] = {key: review[key] for key in ('title', 'verdict', 'label')}
    if sample:
        row = next((r for r in index['rows'] if r['sample_id'] == sample), None)
        if row is None: raise ValueError('unknown_sample')
        result['selected'] = dict(row)
        if sample in visual_reviews:
            result['selected']['visual_review'] = visual_reviews[sample]
        result['prepared'] = read_json(root/'samples'/sample/'prepared.json')
    result['lineage'] = []
    for path in sorted((root/'lineage').glob('*/state.json')):
        state = read_json(path)
        result['lineage'].append({k: state[k] for k in ('stage', 'run_id', 'namespace', 'job_name')})
        result['lineage'][-1]['complete'] = (path.parent/'complete.json').exists()
    return result


def dispatch(server, route, query, plan):
    if route not in ROUTES: return False
    if route == '/specialists':
        server.send_file(page_path('specialists.html')); return True
    batches = plan.get('badcase_specialists', {})
    batch = query.get('batch', ['batch'])[0]
    configured = batches.get(batch)
    if not configured or not (Path(configured)/'index.json').is_file():
        server.reply(404, {'error': 'batch_not_prepared'}); return True
    root = Path(configured)
    try:
        if route == '/api/badcase-specialists':
            data = payload(root, query.get('sample', [None])[0])
            data['batches'] = list(batches)
            server.reply(200, data)
        elif route == '/specialists-video':
            sid = query.get('sample', [''])[0]
            row = next((r for r in read_json(root/'index.json')['rows'] if r['sample_id'] == sid), None)
            if not row: raise ValueError('unknown_sample')
            path = Path(row['source_path'])
            if not path.is_file() or sha256(path) != row['source_sha256']:
                server.reply(409, {'error': 'source_video_changed'})
            else: server.send_file(path)
        else:
            path = safe_child(root/'samples', query.get('path', [''])[0])
            if path.suffix not in {'.jpg', '.json'} or not path.is_file(): raise ValueError('invalid_evidence_file')
            server.send_file(path)
    except (ValueError, KeyError, FileNotFoundError):
        server.reply(404, {'error': 'sample_or_evidence_not_found'})
    return True

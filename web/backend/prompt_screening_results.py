"""只读导出已落盘的筛查结果；不启动推理，不修改实验或人工标签。"""
import json
from pathlib import Path

from web.backend.resources import page_path


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


TASK_NAMES = {
    'going_forward': '向前飞行', 'translation': '水平横移',
    'vertical_moving': '升降', 'rotating': '原地转向',
    'forward_turning': '前进转弯', 'bypassing_objects': '绕过物体',
    'surrounding_objects': '环绕物体', 'passing_through': '穿过通道',
    'gap_crossing': '穿过间隙', 'landing_in_objects': '降落到物体',
    'object_navigation': '目标导航', 'object_search': '目标搜索',
    'precise_navigation': '精确导航', 'road_path_following': '沿路飞行',
    'scene_exploration': '场景探索', 'spatial_grounding': '空间关系定位',
    'specific_shaped_trajectory': '指定形状轨迹',
    'retreating_from_objects': '远离物体',
}


def write_changed(path, data):
    """页面只看到完整快照；没有变化就不反复重写。"""
    value = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
    if path.exists() and path.read_text() == value:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(value)
    temporary.replace(path)


def visible_state(row, active):
    """单路返回的疑点保留，但整条未完成不能显示为已完成。"""
    if row.get('execution') == 'succeeded':
        return row.get('status', 'review')
    if active or row.get('successful_calls', 0):
        return 'running'
    if row.get('failed_calls', 0):
        return 'failed'
    return 'pending'


class ResultsPublisher:
    """从实验快照生成展示副本，公开字段不包含凭据或本机会话路径。"""

    def __init__(self, root, output, page_name, write_page=True):
        self.root, self.output = Path(root), Path(output)
        self.page_stem = 'live_results_two_pass' if 'two_pass' in page_name else 'live_results'
        self.rows = [json.loads(line) for line in (self.root / 'input.jsonl').read_text().splitlines()]
        self.development = set(read(self.root / 'split.json').get('development', []))
        self.cache = {}
        self.frame_cache = {}
        self.frozen = read(self.root / 'FROZEN.json')
        html = page_path('prompt_screening_results.html').read_text()
        html = html.replace('live_results.json', self.page_stem + '.json')
        html = html.replace('live_execution.html', page_name)
        if 'two_pass' in page_name:
            html = html.replace('分窗口检查', '整段视频，两次检查')
        else:
            # 旧基线实际是先核对Prompt，再另开会话盲审；不能画成新版顺序。
            html = html.replace('01 看画面', '01 核对长 Prompt')
            html = html.replace('先不提供 Prompt，检查可见变化', '分窗口核对起点、动作与终点')
            html = html.replace('02 核对长 Prompt', '02 独立看画面')
            html = html.replace('另开会话，核对起点、动作与终点', '不接收 Prompt 或上一轮结论')
        if write_page:
            (self.output / (self.page_stem + '.html')).write_text(html)

    def frame(self, source, frame):
        target = self.output / 'screening_frames' / source['sample_id'] / (frame['frame_id'] + '.jpg')
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() and not target.is_symlink():
            target.symlink_to(Path(frame['path']))
        return dict(frame_id=frame['frame_id'], source_frame=frame['source_frame'],
                    pts_s=frame['pts_s'], sha256=frame['sha256'],
                    url=target.relative_to(self.output).as_posix())

    def detail(self, source, lane, row):
        calls = []
        for window in source['windows']:
            for phase in ['physical', 'prompt']:
                path = (self.root / 'models' / lane / 'calls' / source['sample_id'] /
                        window['window_id'] / phase / 'latest.json')
                try:
                    stamp = path.stat().st_mtime_ns
                except FileNotFoundError:
                    continue
                key = str(path)
                if self.cache.get(key, (None,))[0] != stamp:
                    raw = read(path).get('result', {})
                    # judgment 是模型最终JSON；不公开隐藏推理、请求头和会话位置。
                    self.cache[key] = (stamp, dict(
                        phase=phase, window_id=window['window_id'],
                        start_s=window['start_s'], end_s=window['end_s'],
                        execution=raw.get('execution'), seconds=raw.get('seconds'),
                        model=raw.get('identity', {}).get('actual'),
                        identity_verified=raw.get('identity', {}).get('verified', False),
                    error=raw.get('error'), judgment=raw.get('judgment'),
                    timing_recovered_without_wall_time=raw.get('recovered_after_host_restart', False) and raw.get('seconds') is None,
                    ))
                calls.append(self.cache[key][1])
        if source['sample_id'] not in self.frame_cache:
            self.frame_cache[source['sample_id']] = [self.frame(source, f) for f in source['frames']]
        return dict(sample_id=source['sample_id'], lane=lane,
                    instruction=source['instruction'], video_prompt=source['video_prompt'],
                    source_sha256=source['source_sha256'], prompt_sha256=source['prompt_sha256'],
                    duration_s=source['duration_s'], source_frame_count=source['source_frame_count'],
                    video_url='media/' + Path(source['source_video']).name,
                    first_frame_origin='成片截取的首帧；不是图生视频输入参考图',
                    reference_image_status='缺少真实输入参考图，不能验证参考图一致性',
                    execution=row.get('execution', 'incomplete'),
                    expected_calls=row.get('expected_calls', 2 * len(source['windows'])),
                    successful_calls=row.get('successful_calls', 0),
                    status=row.get('status', 'incomplete'), calls=calls,
                    frames=self.frame_cache[source['sample_id']],
                    human_review='unreviewed', training_eligible=False,
                    protocol_sha256=self.frozen.get('protocol_sha256'),
                    code_sha256=self.frozen.get('code_sha256'))

    def update(self, live):
        lanes = {r['lane']: r for r in live['lanes']}
        indices = {lane: {r['sample_id']: r for r in read(
            self.root / 'models' / lane / 'index.json').get('rows', [])} for lane in lanes}
        active = {lane: {r['sample_id'] for r in d['active']} for lane, d in lanes.items()}
        samples = []
        for source in self.rows:
            sid = source['sample_id']
            item = dict(sample_id=sid, task=source['task_id'],
                        task_name=TASK_NAMES.get(source['task_id'], source['task_id']),
                        development=sid in self.development, lanes={})
            for lane in lanes:
                row = indices[lane].get(sid, {})
                url = self.page_stem + '/' + lane + '/' + sid + '.json'
                item['lanes'][lane] = dict(
                    state=visible_state(row, sid in active[lane]),
                    successful_calls=row.get('successful_calls', 0),
                    expected_calls=row.get('expected_calls', 2 * len(source['windows'])),
                    failed_calls=row.get('failed_calls', 0), detail_url=url,
                    partial_finding=bool(row.get('findings')) and row.get('execution') != 'succeeded')
                if row.get('successful_calls') or row.get('failed_calls'):
                    write_changed(self.output / url, self.detail(source, lane, row))
            samples.append(item)
        write_changed(self.output / (self.page_stem + '.json'), dict(
            updated_at=live['updated_at'], workflow=live['workflow'], lanes=live['lanes'],
            samples=samples, human_confirmation_complete=False, training_eligible=False))

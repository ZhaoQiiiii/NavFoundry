"""页面展示真执行状态；导出公开数据不带会话路径或输入中的人工标签。"""
import json
from pathlib import Path

from video2data.web.backend.prompt_screening_results import ResultsPublisher, visible_state


def test_partial_issue_stays_in_progress():
    assert visible_state({'execution': 'incomplete', 'status': 'reject',
                          'successful_calls': 1}, False) == 'running'
    assert visible_state({'execution': 'succeeded', 'status': 'reject'}, False) == 'reject'
    assert visible_state({'execution': 'incomplete', 'failed_calls': 1}, False) == 'failed'
    assert visible_state({}, False) == 'pending'


def test_monitor_ignores_stale_requests_and_completed_lane_capacity(tmp_path):
    import os
    import time
    from video2data.web.backend.prompt_screening_monitor import status
    (tmp_path / 'input.jsonl').write_text(json.dumps(dict(sample_id='x', source_video='/tmp/x.mp4')))
    (tmp_path / 'FROZEN.json').write_text('{}')
    for lane, state in [('luna','running'), ('terra','waiting_regression_review')]:
        folder=tmp_path/'models'/lane; (folder/'active').mkdir(parents=True)
        (folder/'execution.json').write_text(json.dumps(dict(pid=os.getpid(),status=state,workers=2)))
        for name,pid in [('current',os.getpid()),('stale',-1)]:
            (folder/'active'/(name+'.json')).write_text(json.dumps(dict(
                sample_id='x',scheduler_pid=pid,started_at=time.time())))
    observed=status(tmp_path)
    assert observed['target_concurrency']==2
    assert observed['active_calls']==1
    assert observed['lanes'][1]['running'] is False


def test_export_uses_raw_final_judgment_without_private_metadata(tmp_path):
    root = tmp_path / 'run'; root.mkdir()
    output = tmp_path / 'page'; output.mkdir()
    image = tmp_path / 'frame.jpg'; image.write_bytes(b'fixture')
    source = dict(sample_id='sample_a', source_video='/private/videos/a.mp4',
                  source_sha256='video_hash', prompt_sha256='prompt_hash', task_id='rotating',
                  instruction='转向', video_prompt='Camera turns.', human_label='secret_label',
                  duration_s=1.0, source_frame_count=24,
                  frames=[dict(frame_id='f0000', source_frame=0, pts_s=0.0,
                               sha256='frame_hash', path=str(image))],
                  windows=[dict(window_id='whole_video', start_s=0, end_s=1)])
    (root / 'input.jsonl').write_text(json.dumps(source))
    (root / 'FROZEN.json').write_text('{}')
    (root / 'split.json').write_text(json.dumps(dict(development=['sample_a'])))
    final = dict(summary='真实模型最终回答', checks=[], findings=[])
    for lane in ['luna', 'terra']:
        folder = root / 'models' / lane; folder.mkdir(parents=True)
        (folder / 'index.json').write_text(json.dumps(dict(rows=[dict(
            sample_id='sample_a', execution='incomplete', status='reject',
            successful_calls=1, expected_calls=2, failed_calls=0,
            findings=[dict(reason='partial finding')])])))
        call = folder / 'calls/sample_a/whole_video/physical/latest.json'
        call.parent.mkdir(parents=True)
        call.write_text(json.dumps(dict(result=dict(execution='succeeded', seconds=3,
            identity=dict(actual='actual_model', verified=True, session_file='/private/session'),
            judgment=final, private_token='secret_token'))))
    publisher = ResultsPublisher(root, output, 'live_execution_two_pass.html')
    live = dict(updated_at='now', workflow='whole-video-two-pass-v1',
                lanes=[dict(lane=l, active=[]) for l in ['luna', 'terra']])
    publisher.update(live)
    payload = json.loads((output / 'live_results_two_pass/luna/sample_a.json').read_text())
    assert payload['calls'][0]['judgment'] == final
    assert payload['calls'][0]['model'] == 'actual_model'
    assert payload['human_review'] == 'unreviewed'
    assert payload['training_eligible'] is False
    serialized = json.dumps(payload)
    for private in ['secret_label', 'secret_token', '/private/session', '/private/videos']:
        assert private not in serialized
    summary = json.loads((output / 'live_results_two_pass.json').read_text())
    assert summary['samples'][0]['lanes']['luna']['state'] == 'running'
    assert summary['samples'][0]['lanes']['luna']['partial_finding'] is True
    assert (output / payload['frames'][0]['url']).read_bytes() == b'fixture'

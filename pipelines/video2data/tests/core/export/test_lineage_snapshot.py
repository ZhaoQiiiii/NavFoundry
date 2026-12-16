"""Read-only Run lineage snapshot extracted from the run viewer."""
import json
from pathlib import Path

import pytest

from video2data.shared.storage.local import atomic_json
from video2data.tests.fixtures.video_config import config
from video2data.core.pipeline import manual


@pytest.fixture(autouse=True)
def offline_lineage(monkeypatch):
    monkeypatch.setattr(
        'video2data.shared.lineage.client.Outbox.drain',
        lambda *a, **k: {'pending': 1, 'sent': 0})


def test_lineage_view_uses_current_run_receipts(config):
    from video2data.core.export.lineage import lineage_view
    rid = manual.initialize(config)['run_id']
    manual.step(config, rid, 'register')
    other_rid = manual.initialize(config)['run_id']
    run = Path(config['root']) / 'runs' / rid
    other = Path(config['root']) / 'runs' / other_rid
    atomic_json(run / 'sequence_exports' / 'dataset_aaa.json', {
        'run_id': rid, 'dataset_id': 'dataset_aaa',
        'dataset_dir': '/out/dataset_aaa',
        'manifest_uri': 'file:///out/dataset_aaa/manifest.json',
        'manifest_sha256': 'a' * 64, 'execution': 'succeeded',
    })
    atomic_json(other / 'sequence_exports' / 'dataset_bbb.json', {
        'run_id': other_rid, 'dataset_id': 'dataset_bbb',
        'dataset_dir': '/out/dataset_bbb',
        'manifest_uri': 'file:///out/dataset_bbb/manifest.json',
        'manifest_sha256': 'b' * 64, 'execution': 'succeeded',
    })
    view = lineage_view(Path(config['root']), rid)
    assert view['run_id'] == rid
    assert view['namespace'] == config['namespace']
    stages = {row['stage']: row for row in view['stages']}
    assert list(stages) == ['register', 'quality', 'analysis', 'vipe']
    assert stages['register']['execution'] == 'succeeded'
    assert stages['quality']['execution'] == 'not_executed'
    assert stages['vipe']['execution'] == 'not_executed'
    assert view['dataset']['dataset_id'] == 'dataset_aaa'
    assert 'dataset_bbb' not in json.dumps(view)
    assert 'raw=1' in view['raw_graph_url']


def test_lineage_view_reports_failed_stage_state(config):
    from video2data.core.export.lineage import lineage_view
    rid = manual.initialize(config)['run_id']
    run = Path(config['root']) / 'runs' / rid
    atomic_json(run / 'state.json', {
        'run_id': rid, 'execution': 'interrupted', 'failed_stage': 'vipe',
        'error_code': 'vipe_process_failed'})
    atomic_json(run / 'stages' / 'vipe.state.json', {
        'stage': 'vipe', 'run_id': '11111111-1111-1111-1111-111111111111',
        'execution': 'failed', 'error_code': 'vipe_process_failed',
        'input_dataset': 'analysis_x'})
    view = lineage_view(Path(config['root']), rid)
    stages = {row['stage']: row for row in view['stages']}
    assert stages['vipe']['execution'] == 'failed'
    assert stages['vipe']['reason'] == 'vipe_process_failed'
    assert stages['vipe']['run_id'] == '11111111-1111-1111-1111-111111111111'
    assert stages['quality']['execution'] == 'not_executed'
    assert view['error_code'] == 'vipe_process_failed'
    (run / 'stages' / 'vipe.state.json').unlink()
    fallback = lineage_view(Path(config['root']), rid)
    stages = {row['stage']: row for row in fallback['stages']}
    assert stages['vipe']['execution'] == 'failed'
    assert stages['vipe']['reason'] == 'vipe_process_failed'


def test_lineage_module_import_does_not_load_workflow_or_web(tmp_path):
    import os
    import subprocess
    import sys
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[4])
    code = (
        "import sys\n"
        "from video2data.core.export.lineage import lineage_view\n"
        "assert callable(lineage_view)\n"
        "for prefix in ('video2data.core.pipeline.workflow', 'video2data.core.web'):\n"
        "    assert not any(n == prefix or n.startswith(prefix + '.') for n in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path,
        env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr

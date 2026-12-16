"""Preview real CPU artifacts without publication or operator side effects."""
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import requests

from video2data.shared.storage.local import atomic_json, read_json
from video2data.tests.fixtures.video_config import config
from video2data.core import manual
from video2data.core.web.backend.manual_preview import preview, preview_file
from video2data.core.web.backend.server import handler


@pytest.fixture(autouse=True)
def offline_lineage(monkeypatch):
    monkeypatch.setattr('video2data.shared.lineage.client.Outbox.drain', lambda *a, **k: {'pending': 1, 'sent': 0})


def test_unpublished_visuals_read_only_and_no_future_results(config, monkeypatch):
    rid = manual.initialize(config)['run_id']
    manual.step(config, rid, 'register')
    manual.step(config, rid, 'quality')
    run = Path(config['root'])/'runs'/rid
    before = {str(p): p.stat().st_mtime_ns for p in run.rglob('*') if p.is_file()}
    monkeypatch.setattr('video2data.core.stages.registry.REGISTRY.invoke', lambda *a, **k: pytest.fail('preview invoked an operator'))
    first = preview(config['root'], rid, 'register')
    assert 'quality' not in first['rows'][0]
    shown = preview(config['root'], rid, 'quality')
    assert shown['rows'][0]['quality']['frame_count'] == 23
    assert 'published' not in shown and not shown['training_eligible']
    assert shown['seconds'] > 0
    assert any(f['path'].endswith('.mp4') for f in shown['files'])
    assert before == {str(p): p.stat().st_mtime_ns for p in run.rglob('*') if p.is_file()}


def test_frontend_uses_only_core_stages():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "core/web/frontend"
    managed = [
        root / "pages/manual.html",
        root / "assets/dataset_review.js",
    ]
    text = "\n".join(path.read_text(encoding="utf-8")
                     for path in managed if path.is_file())
    for name in ("duplicates", "caption", "semantic_gate",
                 "segments", "publish"):
        assert not re.search(r'["\']' + name + r'["\']', text)


def test_preview_media_allowlist_integrity_and_http(config):
    rid = manual.initialize(config)['run_id']
    manual.step(config, rid, 'register')
    media = next(f['path'] for f in preview(config['root'], rid, 'register')['files'] if f['path'].endswith('.mp4'))
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler(config['root'], rid))
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    base = 'http://127.0.0.1:'+str(server.server_port)
    try:
        page=requests.get(base+'/manual')
        assert page.status_code==200 and '目的与算法原理' in page.text
        assert '使用的算法 / 模型' in page.text and '处理环节' in page.text
        assert 'ViPE' in page.text and '原理 · 说人话' in page.text
        assert 'Caption' not in page.text
        assert '/results' not in page.text and '/intermediates' not in page.text
        assert 'catalog' not in page.text and 'published' not in page.text
        assert 'charset=utf-8' in page.headers['Content-Type']
        assert "if(s.artifacts_valid)d=await json('/api/stage-preview?stage='+key)" in page.text
        assert "s.artifacts_valid?d?.seconds:null" in page.text
        assert '本阶段正在处理。完整结果落盘后再展示' in page.text
        for removed in ('/results', '/overview', '/timing', '/intermediates',
                        '/api/catalog', '/api/trace?sample=test_video&frame=0'):
            assert requests.get(base+removed).status_code == 404, removed
        lineage_page = requests.get(base+'/lineage')
        assert lineage_page.status_code == 200
        assert 'api/lineage-view' in lineage_page.text
        assert '空白' not in lineage_page.text
        assert requests.get(base+'/api/stage-preview', params={'stage':'register'}).status_code == 200
        response = requests.get(base+'/stage-media', params={'stage':'register', 'path':media}, headers={'Range':'bytes=0-31'})
        assert response.status_code == 206 and len(response.content) == 32
        for path in ('../../config.json', 'config.json', '/etc/passwd'):
            assert requests.get(base+'/stage-media', params={'stage':'register', 'path':path}).status_code == 400
        assert requests.get(base+'/api/stage-preview?stage=caption').status_code == 404
        assert requests.post(base+'/api/stage-preview', json={'stage':'caption'}).status_code == 403
        file = preview_file(config['root'], rid, 'register', media)
        file.write_bytes(b'changed')
        with pytest.raises(ValueError, match='changed_stage_artifact'):
            preview_file(config['root'], rid, 'register', media)
    finally:
        server.shutdown(); server.server_close(); thread.join()


def test_preview_rejects_modified_receipt(config):
    rid = manual.initialize(config)['run_id']; manual.step(config, rid, 'register')
    path = Path(config['root'])/'runs'/rid/'stages/register.json'
    value = read_json(path); value['value'][0]['sample_id'] = 'tampered'; atomic_json(path,value)
    with pytest.raises(ValueError, match='changed_stage_manifest'):
        preview(config['root'], rid, 'register')


def test_manual_page_copy_command_uses_core_module():
    page = Path(__file__).resolve().parents[1] / "core/web/frontend/pages/manual.html"
    html = page.read_text(encoding="utf-8")
    assert "-m video2data.core step" in html
    assert "video2data.workflows.web_video_to_dataset" not in html

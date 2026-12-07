import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from video2data.common.storage.local import read_json
from video2data.configs.sections import load_task_settings
from video2data.tasks.annotation.vlm_caption.background_studio import rewrite

class FakeClient:
    calls=0
    def __init__(self,c,require_vision=False):self.config=c;self.receipts=[]
    def post(self,payload,context):
        type(self).calls+=1;self.receipts.append({'seconds':1,'status':'succeeded'})
        return {'model':self.config['model'],'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'h3_prompt':'A peaceful civilian quadcopter approaches the observer in an overcast city square. Preserve the reference aircraft rigid structure, with one continuous camera shot.','explanation_zh':'保留外形参考，改成阴天城市。'})}}]}

class RewriteTests(unittest.TestCase):
    def test_cache_is_bound_to_observation_requirements_and_model(self):
        with tempfile.TemporaryDirectory() as temp,patch('video2data.tasks.annotation.vlm_caption.background_studio.SharedModelClient',FakeClient):
            FakeClient.calls=0;c={'model':'test-deepseek'};caption={'caption':'无人机从远处飞近。','source_sha256':'a'*64}
            a=rewrite(caption,'city square',temp,c)
            self.assertEqual(a,rewrite(caption,'city square',temp,c));self.assertEqual(FakeClient.calls,1)
            self.assertEqual(read_json(Path(temp)/'raw_response.json')['model'],'test-deepseek')
            for cap,base,config in [(caption,'ocean',c),(caption|{'source_sha256':'b'*64},'city square',c),(caption,'city square',{'model':'other'})]:
                with self.assertRaises(ValueError):rewrite(cap,base,temp,config)
            self.assertEqual(FakeClient.calls,1)

    def test_observer_rejects_truncated_response_and_preserves_it(self):
        import cv2,numpy as np
        from video2data.tasks.annotation.vlm_caption.scene_caption import caption_video
        class Truncated:
            config={'model':'Qwen3.8-Flash-Next'}
            def post(self,payload,context):
                assert payload['chat_template_kwargs']=={'enable_thinking':False}
                assert payload['reasoning_effort']=='none'
                return {'model':self.config['model'],'choices':[{'finish_reason':'length','message':{'content':'{"caption":"cut'}}]}
        with tempfile.TemporaryDirectory() as temp:
            video=Path(temp)/'source.mp4';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),24,(64,48))
            for i in range(24):writer.write(np.full((48,64,3),i,dtype=np.uint8))
            writer.release();out=Path(temp)/'observation'
            with self.assertRaisesRegex(ValueError,'caption_response_truncated'):caption_video(video,out,Truncated(),purpose='background_studio',samples=13)
            self.assertEqual(read_json(out/'raw_response.json')['choices'][0]['finish_reason'],'length')


def test_unified_background_config_controls_service_network_and_vlm(tmp_path):
    root = Path(__file__).resolve().parents[3]
    base = root / "pipelines/video2data/configs/base.yaml"
    child = tmp_path / "site.yaml"
    child.write_text(
        f"extends: {base}\n"
        "tasks:\n  background_studio:\n"
        "    root: studio\n    public: studio-public\n"
        "    listen_host: 0.0.0.0\n    allowed_hosts: [192.168.1.9]\n"
        "    max_pending: 3\n"
        "    service: {ca_file: certs/ca.pem}\n")
    settings = load_task_settings(child, "background_studio")
    assert settings["root"] == str(tmp_path / "studio")
    assert settings["public"] == str(tmp_path / "studio-public")
    assert settings["service"]["origin"] == "https://YOUR_MAAS_HOST:8143"
    assert settings["service"]["ca_file"] == str(tmp_path / "certs/ca.pem")
    assert settings["listen_host"] == "0.0.0.0"
    assert settings["allowed_hosts"] == ["192.168.1.9"]
    assert settings["max_pending"] == 3
    assert "vlm" not in settings

    enabled_child = tmp_path / "site-vlm.yaml"
    enabled_child.write_text(
        f"extends: {base}\n"
        "tasks:\n  background_studio:\n    vlm:\n      enabled: true\n")
    enabled = load_task_settings(enabled_child, "background_studio")
    assert enabled["vlm"]["observer"]["revision"] == "maas-qwen38"
    assert enabled["vlm"]["rewriter"]["api_key_env"] == "BACKGROUND_MAAS_API_KEY"
    assert enabled["vlm"]["rewriter"]["accepted_response_models"] == [
        "deepseek-v4.1-flash-1017-h20"]
    assert "enabled" not in enabled["vlm"]


def test_background_studio_main_passes_config_and_vlm(tmp_path, monkeypatch):
    from video2data.web.backend import background_studio as module
    captured = {}

    def extracted(vlm_enabled):
        value = {
            "root": str(tmp_path / "studio-root"),
            "public": str(tmp_path / "public"), "service": {},
            "listen_host": "127.0.0.1", "allowed_hosts": [],
            "max_pending": 2}
        if vlm_enabled:
            value["vlm"] = {"observer": {"model": "observer"},
                            "rewriter": {"model": "rewriter"}}
        return value

    class FakeStudio:
        def __init__(self, *args, **kwargs):
            captured["studio"] = args

        def worker(self):
            pass

    class FakeServer:
        def __init__(self, *args, **kwargs):
            pass

        def serve_forever(self):
            pass

    class FakeThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(module, "Studio", FakeStudio)
    monkeypatch.setattr(module, "ThreadingHTTPServer", FakeServer)
    monkeypatch.setattr(module.threading, "Thread", FakeThread)
    monkeypatch.setenv("R2V_MAAS_USER", "user")
    monkeypatch.setenv("R2V_MAAS_PASSWORD", "secret")
    config = tmp_path / "site.yaml"
    config.write_text("placeholder: true\n")
    for enabled in (False, True):
        captured.clear()
        monkeypatch.setattr(
            module, "load_task_settings",
            lambda path, task, vlm=enabled: captured.update(
                path=path, task=task) or extracted(vlm))
        monkeypatch.setattr(sys, "argv",
                            ["background_studio", "--config", str(config)])
        module.main()
        assert captured["task"] == "background_studio"
        assert captured["path"] == str(config)
        vlm = captured["studio"][5]
        assert (vlm is None) is (not enabled)
        if enabled:
            assert vlm["observer"]["model"] == "observer"
            assert vlm["rewriter"]["model"] == "rewriter"


if __name__=='__main__':unittest.main()

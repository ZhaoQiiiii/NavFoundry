"""只验证配置与输入合同，伪媒体不计入真实效果统计。"""
import json
from pathlib import Path
from unittest.mock import patch
import pytest
import yaml
from video2data.common.storage.local import sha256
from scripts.video2data.generation.prepare_asset_variations import prepare
from video2data.tests.test_run_config import sectioned_config, valid_config


def unified_config(directory, update=None):
    config = valid_config()
    config.update(sectioned_config())
    config["run"]["work_root"] = str(directory / "work")
    config["run"]["output_root"] = str(directory / "out")
    if update:
        update(config)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "base.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def service_profile(path):
    path.write_text(json.dumps({"service": {}, "generation": {
        "model": "minimax-h3-pro5000-1-dynamic", "seed": 1,
        "width": 768, "height": 432, "num_frames": 73, "fps": 24,
        "steps": 4}}))
    return path


def fake_media(facts):
    def frame(source, target, at):
        Path(target).write_bytes(b"frame")
    return (patch('scripts.video2data.generation.prepare_asset_variations.probe',
                  return_value=facts),
            patch('scripts.video2data.generation.prepare_asset_variations.extract_frame',
                  side_effect=frame),
            patch('scripts.video2data.generation.prepare_asset_variations.publish'))


def test_generic_asset_uses_own_identity_and_local_dimensions(tmp_path):
    video=tmp_path/'mug.mp4';video.write_bytes(b'fixture')
    config=tmp_path/'config.json';config.write_text(json.dumps({'sources':[{
        'id':'mug','label':'陶瓷杯','path':'mug.mp4','description':'a ceramic mug',
        'preserve':'handle and cup shape','sha256':sha256(video)}],
        'background':[{'id':'garden','label':'花园','text':'a garden backdrop'}],
        'imaging':[{'id':'noise','label':'噪声'}]}))
    service=tmp_path/'service.json';service.write_text(json.dumps({'service':{},'generation':{
        'model':'minimax-h3-pro5000-1-dynamic','seed':1,'width':768,'height':432,
        'num_frames':73,'fps':24,'steps':4}}))
    facts={'streams':[{'codec_type':'video','width':1280,'height':720,'r_frame_rate':'30/1','nb_read_frames':'16'}]}
    def frame(source,target,at):Path(target).write_bytes(b'frame')
    with patch('scripts.video2data.generation.prepare_asset_variations.probe',return_value=facts), \
         patch('scripts.video2data.generation.prepare_asset_variations.extract_frame',side_effect=frame), \
         patch('scripts.video2data.generation.prepare_asset_variations.publish'):
        path=prepare(config,service,tmp_path/'run',tmp_path/'public')
        plan=json.loads(path.read_text());generated,local=plan['cases']
        assert 'ceramic mug' in generated['prompt']
        assert 'aircraft' not in generated['prompt']
        assert generated['reference_frame_times']==[0,0.5]
        assert local['width']==1280 and local['height']==720 and local['num_frames']==16
        assert local['fps']==30 and local['generation_mode']=='postprocess'
        video.write_bytes(b'changed')
        with pytest.raises(ValueError,match='source_hash_mismatch'):
            prepare(config,service,tmp_path/'run',tmp_path/'public')


def test_low_resolution_restores_input_dimensions():
    from video2data.tasks.processing.standardize.video_effect import effect_parameters
    with patch('subprocess.check_output',return_value='libx264 '):
        assert effect_parameters('low_resolution',7,1280,720)['filter']=='scale=640:360:flags=area,scale=1280:720:flags=bilinear'

@pytest.mark.parametrize('times',[[0,1,2],[0,0.001],[0,99],[-1,1],[0,float('nan')]])
def test_reference_time_selection(tmp_path,times):
    video=tmp_path/'asset.mp4';video.write_bytes(b'fixture')
    config=tmp_path/'config.json';config.write_text(json.dumps({'sources':[{
        'id':'asset','label':'参考','path':str(video),'description':'ordinary art','preserve':'shape',
        'reference_times_s':times}], 'background':[{'id':'garden','label':'花园'}]}))
    profile=tmp_path/'profile.json';profile.write_text(json.dumps({'service':{},'generation':{
        'model':'minimax-h3-pro5000-1-dynamic','seed':1}}))
    facts={'streams':[{'codec_type':'video','width':768,'height':432,'r_frame_rate':'24/1','nb_read_frames':'120'}]}
    with patch('scripts.video2data.generation.prepare_asset_variations.probe',return_value=facts), \
         patch('scripts.video2data.generation.prepare_asset_variations.extract_frame',side_effect=lambda s,t,a:Path(t).write_bytes(b'frame')), \
         patch('scripts.video2data.generation.prepare_asset_variations.publish'):
        if times==[0,1,2]:
            result=prepare(config,profile,tmp_path/'run',tmp_path/'public')
            assert json.loads(result.read_text())['cases'][0]['reference_frame_times']==times
        else:
            with pytest.raises(ValueError,match='reference_times_need'):
                prepare(config,profile,tmp_path/'run',tmp_path/'public')


def test_unified_preset_resolves_relative_source_and_generation_override(tmp_path):
    base_dir = tmp_path / "base"
    base = unified_config(base_dir)
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "clips").mkdir()
    video = site_dir / "clips/site.mp4"
    video.write_bytes(b"fixture")
    task = {
        "sources": [{
            "id": "mug", "label": "陶瓷杯", "path": "clips/site.mp4",
            "description": "a ceramic mug", "preserve": "handle and cup shape",
            "sha256": sha256(video)}],
        "generation": {"seed": 7}}
    site = site_dir / "site.yaml"
    site.write_text(
        "extends: ../base/base.yaml\n" + yaml.safe_dump({
            "tasks": {"asset_variations": {"presets": {"asset": task}}}},
            sort_keys=False))
    service = service_profile(tmp_path / "service.json")
    facts = {"streams": [{"codec_type": "video", "width": 1280,
                          "height": 720, "r_frame_rate": "30/1",
                          "nb_read_frames": "16"}]}
    probe_patch, frame_patch, publish_patch = fake_media(facts)
    with probe_patch, frame_patch, publish_patch:
        path = prepare(site, service, tmp_path / "run", tmp_path / "public",
                       preset="asset")
        plan = json.loads(path.read_text())
    assert plan["cases"][0]["reference"] == str(video.resolve())
    assert plan["cases"][0]["seed"] == 7
    assert len(plan["cases"]) == 4
    video.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source_hash_mismatch"):
        with probe_patch, frame_patch, publish_patch:
            prepare(site, service, tmp_path / "run", tmp_path / "public",
                    preset="asset")


def test_unified_civilian_flight_preset_keeps_its_source_and_length(tmp_path):
    base = unified_config(tmp_path)
    (tmp_path / "clips").mkdir()
    (tmp_path / "clips/asset.mp4").write_bytes(b"asset")
    flight = tmp_path / "clips/flight.mp4"
    flight.write_bytes(b"flight")
    service = service_profile(tmp_path / "service.json")
    facts = {"streams": [{"codec_type": "video", "width": 1280,
                          "height": 720, "r_frame_rate": "24/1",
                          "nb_read_frames": "400"}]}
    probe_patch, frame_patch, publish_patch = fake_media(facts)
    with probe_patch, frame_patch, publish_patch:
        path = prepare(base, service, tmp_path / "run", tmp_path / "public",
                       preset="civilian_flight")
        plan = json.loads(path.read_text())
    assert plan["cases"][0]["reference"] == str(flight.resolve())
    assert len(plan["cases"]) == 2
    assert all(case["num_frames"] == 362 for case in plan["cases"])

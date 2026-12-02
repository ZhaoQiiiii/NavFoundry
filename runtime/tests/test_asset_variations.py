"""只验证配置与输入合同，伪媒体不计入真实效果统计。"""
import json
from pathlib import Path
from unittest.mock import patch
import pytest
from common.storage.local import sha256
from scripts.generation.prepare_asset_variations import prepare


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
    with patch('scripts.generation.prepare_asset_variations.probe',return_value=facts), \
         patch('scripts.generation.prepare_asset_variations.extract_frame',side_effect=frame), \
         patch('scripts.generation.prepare_asset_variations.publish'):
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
    from drone_pipeline.tasks.processing.standardize.video_effect import effect_parameters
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
    with patch('scripts.generation.prepare_asset_variations.probe',return_value=facts), \
         patch('scripts.generation.prepare_asset_variations.extract_frame',side_effect=lambda s,t,a:Path(t).write_bytes(b'frame')), \
         patch('scripts.generation.prepare_asset_variations.publish'):
        if times==[0,1,2]:
            result=prepare(config,profile,tmp_path/'run',tmp_path/'public')
            assert json.loads(result.read_text())['cases'][0]['reference_frame_times']==times
        else:
            with pytest.raises(ValueError,match='reference_times_need'):
                prepare(config,profile,tmp_path/'run',tmp_path/'public')

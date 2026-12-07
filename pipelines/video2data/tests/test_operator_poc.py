import json
from pathlib import Path
import pytest
from video2data.tasks.processing.prepare_analysis import prepare_analysis
from video2data.video_curation.test_curation import config
from video2data.common.io.video import probe

def test_fixed_and_hybrid_use_distinct_cut_policies(config,tmp_path,monkeypatch):
    import scenedetect
    class Frame:
        def __init__(self,n):self.n=n
        def get_frames(self):return self.n
    monkeypatch.setattr(scenedetect,'detect',lambda *a,**kw:[(Frame(0),Frame(5)),(Frame(5),Frame(23))])
    source=config['inputs'][0];_,pts=probe(source['path'])
    qc={'readable':True,'pts':pts,'hard_boundaries':[]}
    bounds={}
    for strategy in ('fixed','hybrid'):
        folder=tmp_path/strategy;folder.mkdir()
        result=prepare_analysis(source,qc,folder,{'max_seconds':1,'segmentation_strategy':strategy})
        bounds[strategy]=[w['start_frame'] for w in result['windows']]
        assert [i for w in result['windows'] for i in range(w['start_frame'],w['end_frame_exclusive'])]==list(range(23))
        assert not list(folder.glob('*.mp4'))
    assert bounds['fixed']==[0,10,20]
    assert bounds['hybrid']==[0,5,15]
    with pytest.raises(ValueError,match='not_implemented'):
        prepare_analysis(source,qc,tmp_path,{'segmentation_strategy':'event'})

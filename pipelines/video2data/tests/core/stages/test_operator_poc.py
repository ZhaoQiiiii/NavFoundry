import json
import os
import subprocess
import sys
from pathlib import Path
import pytest
from video2data.core.stages.analysis import prepare_analysis
from video2data.tests.fixtures.video_config import config
from video2data.shared.io.video import probe


def test_stage_packages_import_without_annotation(tmp_path):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[4])
    code = (
        "import sys\n"
        "import video2data.core.stages.register\n"
        "import video2data.core.stages.quality\n"
        "import video2data.core.stages.analysis\n"
        "from video2data.core.stages.vipe import shared as models\n"
        "assert not hasattr(models, 'local_endpoint')\n"
        "assert not hasattr(models, 'parse_annotation')\n"
        "assert not any(name.startswith('video2data.shared.tasks.annotation')\n"
        "               for name in sys.modules)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                            env=environment, capture_output=True, text=True,
                            timeout=30)
    assert result.returncode == 0, result.stderr


def test_quality_and_analysis_default_thresholds_are_preserved():
    from video2data.core.stages import analysis, quality

    expected_quality = {
        "blur_variance": 50, "dark_ratio": .8, "bright_ratio": .8,
        "freeze_mae": .25, "freeze_seconds": 1.0, "flicker_delta": 15,
        "time_gap_seconds": 1.0,
    }
    for key, value in expected_quality.items():
        assert quality.DEFAULTS[key] == value
    assert analysis.DEFAULTS["scene_threshold"] == 27.0
    assert analysis.DEFAULTS["max_seconds"] == 10.0


def test_analysis_uses_own_defaults_not_quality_defaults(config, tmp_path,
                                                         monkeypatch):
    from video2data.core.stages import analysis, quality

    source = config["inputs"][0]
    _, pts = probe(source["path"])
    monkeypatch.setitem(quality.DEFAULTS, "max_seconds", 1.0)
    monkeypatch.setitem(quality.DEFAULTS, "scene_threshold", 999.0)
    result = prepare_analysis(
        source, {"readable": True, "pts": pts, "hard_boundaries": []},
        tmp_path / "analysis", {})
    assert len(result["windows"]) == 1
    assert result["thresholds"]["max_seconds"] == 10.0
    assert result["thresholds"]["scene_threshold"] == 27.0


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

"""仅测试小型 ZIP 和固定选择规则，不访问外网，不下载业务数据。"""
import io
import zipfile
from types import SimpleNamespace
import pytest
from video2data.shared.tasks.acquisition.web_video_ingest.sekai import select_clips,fetch_member,Budget


def test_selection_spreads_over_source_recordings_before_reusing_one():
    entries=[];annotations={}
    for prefix in ['a','b','c']:
        for index in range(4):
            stem=f'{prefix}_{index:04d}'
            entries.extend([SimpleNamespace(filename=f'sekai-game-drone/{stem}.mp4'),SimpleNamespace(filename=f'sekai-game-drone/{stem}.npz')])
            annotations[stem+'.mp4']={'cameraFile':stem+'.npz'}
    selected=select_clips(entries,annotations,6)
    assert len(set(selected))==6
    assert [x.split('/')[-1].split('_')[0] for x in selected]==['a','b','c','a','b','c']
    assert selected==select_clips(entries,annotations,6)


def test_member_crc_reuse_and_path_scope(tmp_path):
    data=io.BytesIO()
    with zipfile.ZipFile(data,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('sekai-game-drone/sample.mp4',b'video-data')
        z.writestr('../outside.mp4',b'invalid')
    data.seek(0)
    with zipfile.ZipFile(data) as z:
        result=fetch_member(z,'sekai-game-drone/sample.mp4',tmp_path)
        assert result==fetch_member(z,'sekai-game-drone/sample.mp4',tmp_path)
        with pytest.raises(ValueError,match='unsafe'):fetch_member(z,'../outside.mp4',tmp_path)
        from pathlib import Path
        Path(result['path']).write_bytes(b'corrupted')
        with pytest.raises(ValueError,match='changed'):fetch_member(z,'sekai-game-drone/sample.mp4',tmp_path)


def test_network_budget_fails_before_excess_request():
    budget=Budget(10);budget.reserve(8)
    with pytest.raises(ValueError):budget.reserve(3)
    assert budget.used==8

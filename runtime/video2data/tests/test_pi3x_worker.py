from pathlib import Path
import pytest
from video2data.deploy.models.pi3x_worker import selected_indices, checked_video


@pytest.mark.parametrize('count',[2,12,124,192,300,450])
def test_sampling_explicit_order_and_endpoints(count):
    result=selected_indices(count,10,24)
    assert result[0]==0 and result[-1]==count-1
    assert result==sorted(set(result)) and len(result)<=24


def test_worker_path_scope(tmp_path):
    root=tmp_path/'run';root.mkdir();p=root/'clip.mp4';p.write_bytes(b'video')
    assert checked_video(str(p),root)==p
    other=tmp_path/'other.mp4';other.write_bytes(b'private')
    for value in [str(other),'relative.mp4']:
        with pytest.raises(ValueError):checked_video(value,root)
    link=root/'linked.mp4';link.symlink_to(other)
    with pytest.raises(ValueError):checked_video(str(link),root)


def test_whole_source_requires_exact_allowlist_and_hash(tmp_path):
    import hashlib
    root=tmp_path/'run';root.mkdir();source=tmp_path/'source.mp4';source.write_bytes(b'source')
    allowed=[dict(path=str(source),sha256=hashlib.sha256(b'source').hexdigest())]
    assert checked_video(str(source),root,allowed)==source
    source.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash_mismatch'):checked_video(str(source),root,allowed)


def test_new_pose_labels_do_not_rewrite_historical_wire_names():
    from video2data.common.lineage.naming import dataset_name,job_name
    config=dict(lineage_naming='zh_v2',trajectory={'backend':'pi3x'},inputs=[{'kind':'generated'}])
    assert dataset_name(config,'vipe_'+'a'*32).startswith('06-相机轨迹估计-Pi3X__')
    assert job_name(config,'vipe')=='06-相机轨迹估计-Pi3X'
    config['lineage_naming']='zh_v1'
    assert dataset_name(config,'vipe_'+'a'*32).startswith('06-轨迹估计适用性检查__')


@pytest.mark.parametrize('count',[2,12,39,124,128])
def test_dense_short_video_uses_every_original_frame(count):
    assert selected_indices(count,10,128,'dense_v1')==list(range(count))

@pytest.mark.parametrize('count',[129,192,240,601])
def test_dense_long_video_uses_whole_budget_and_even_gaps(count):
    result=selected_indices(count,1,128,'dense_v1')
    gaps=[b-a for a,b in zip(result,result[1:])]
    assert len(result)==128 and len(set(result))==128
    assert result[0]==0 and result[-1]==count-1
    assert max(gaps)-min(gaps)<=1

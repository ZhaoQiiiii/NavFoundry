import copy
import numpy as np
import pytest
from drone_pipeline.tasks.alignment.camera_pose_estimate.pi3 import normalize, validate_config

def worker():
    return {'status':'ok','result':{'scale_source':'none','trajectory_native':{
        'coord_frame':'relative_to_first_frame_forward_left_up','poses':[
            {'frame_index':i,'position':dict(x=float(i),y=0.,z=0.),
             'euler_angles':dict(yaw=0.,pitch=0.,roll=0.)} for i in [0,3,6]]}}}

def test_native_pi3_preserves_frame_indexes_without_fabricating_intrinsics():
    poses,indexes,intr,scale=normalize(worker(),'demo_worker',7)
    assert indexes.tolist()==[0,3,6]
    assert intr is None
    assert poses[:,2,3].tolist()==[0.,3.,6.]
    assert not poses[:,0,3].any()
    assert scale['policy']=='native_scale_no_multiplier'

@pytest.mark.parametrize('indexes',[[0,3,7],[0,3,3],[0.,3.,6.]])
def test_pi3_rejects_invalid_source_mapping(indexes):
    value=worker()
    for r,i in zip(value['result']['trajectory_native']['poses'],indexes):r['frame_index']=i
    with pytest.raises(ValueError,match='frame_index'):normalize(value,'demo_worker',7)

def test_pi3x_needs_explicit_indexes_and_keeps_scale_metadata_only():
    payload={'coordinate_convention':'OpenCV camera-to-world','camera_poses':np.tile(np.eye(4),(2,1,1)).tolist(),'metric_scale':5}
    with pytest.raises(ValueError,match='explicit_frame'):normalize(payload,'pi3x_reconstruct',4)
    payload['frame_indices']=[0,3];payload['camera_poses'][1][2][3]=2
    poses,_,intr,scale=normalize(payload,'pi3x_reconstruct',4)
    assert poses[1,2,3]==2 and intr is None and scale['metric_scale']==5

def test_pi3_rejects_unknown_coordinates_and_automatic_scaling():
    payload=worker();payload['result']['scale_source']='moge'
    with pytest.raises(ValueError,match='scale_source'):normalize(payload,'demo_worker',7)
    with pytest.raises(ValueError,match='loopback'):validate_config({'endpoint':'http://example.com:8002/infer_traj'})

def test_operators_resolve_to_responsibility_implementations():
    from importlib import import_module
    from drone_pipeline.tasks.registry import REGISTRY
    for name in ('register','quality','analysis','vipe','pi3','qwen','semantic_gate','segments','publish','verify'):
        operator=REGISTRY.get(name)
        module,attr=operator.target.split(':')
        fn=getattr(import_module(module),attr)
        assert fn.__module__.startswith('drone_pipeline.tasks.')

def test_vipe_entry_does_not_import_adapter_as_official_package(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path
    from drone_pipeline.tasks.alignment.camera_pose_estimate import vipe
    package=tmp_path/'vipe'/'cli';package.mkdir(parents=True)
    (package.parent/'__init__.py').write_text('')
    (package/'__init__.py').write_text('')
    (package/'main.py').write_text('print("official_package_selected")')
    env=os.environ.copy();env['PYTHONPATH']=str(tmp_path);env.pop('HF_HUB_OFFLINE',None)
    result=subprocess.run([sys.executable,str(Path(vipe.__file__).with_name('vipe_entry.py'))],env=env,capture_output=True,text=True)
    assert result.returncode==0 and 'official_package_selected' in result.stdout


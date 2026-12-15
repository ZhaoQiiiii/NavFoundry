import io
import json
import os
from pathlib import Path
from dataclasses import replace
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import uuid
import zipfile

import numpy as np
import pytest
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore

from video2data.common.data_io.layout import video_key
from video2data.common.storage.local import sha256, read_json, atomic_json, local_path, inventory
from video2data.common.lineage.client import Outbox, make_event
from video2data.config import Config
from video2data.tasks.acquisition import acquire
from video2data.tasks.base import DataError
from video2data.tasks.processing import xyz_from_cloud
from video2data.tasks.evaluation import verify_files
from video2data.workflows.mine_rosbag_to_dataset.workflow import MineReviewWorkflow


def cloud(index=0, invalid=False, frame_id="world", header_ns=None):
    store = get_typestore(Stores.ROS1_NOETIC)
    types = store.types
    ts = header_ns if header_ns is not None else 1_000_000_000 + index*100_000_000
    header = types["std_msgs/msg/Header"](index,types["builtin_interfaces/msg/Time"](ts//10**9,ts%10**9),frame_id)
    fields = [types["sensor_msgs/msg/PointField"](n,k*4,7,1) for k,n in enumerate(("x","y","z"))]
    xyz = np.array([[0+index*.1,0,1],[1,1,2],[-1,1,3],[float("nan"),2,0]],np.float32)
    return types["sensor_msgs/msg/PointCloud2"](header,1,len(xyz),fields,False,8 if invalid else 12,
                 len(xyz)*12,np.frombuffer(xyz.tobytes(),np.uint8),False)


def make_bag(path, invalid=False, frame_change=False):
    store = get_typestore(Stores.ROS1_NOETIC)
    with Writer(path) as writer:
        connection = writer.add_connection("/cloud_registered_no_point_filter","sensor_msgs/msg/PointCloud2",typestore=store)
        for i in range(6):
            msg = cloud(i,invalid=invalid,frame_id="other" if frame_change and i==2 else "world")
            writer.write(connection,1_000_000_000+i*100_000_000,store.serialize_ros1(msg,msg.__msgtype__))
    return path


@pytest.fixture
def config(tmp_path):
    source = make_bag(tmp_path/"input.bag")
    return Config(root=tmp_path/"output",source=source,acquisition_complete=True,max_frames=4,
                  stride=1,grid=32,chunk_size=2,executor="serial",endpoint="http://127.0.0.1:1",
                  ffmpeg=os.environ.get("DRONE_FFMPEG","ffmpeg"))


def test_sample_id_backward_compatibility():
    assert video_key({"sample_id":"episode_ab"})=="episode_ab"
    assert video_key({"video_id":"old"})=="old"
    for value in ("../bad","a/b","a\\b",".."):
        with pytest.raises(ValueError): video_key({"sample_id":value})


def test_acquisition_readonly_and_content_id(config):
    before=sha256(config.source)
    item=acquire(config)
    assert item["acquisition_info"]["message_count"]==6
    assert sha256(config.source)==before
    assert item["sample_id"].startswith("episode_") and "video_id" not in item
    assert item["training_eligible"] is False
    assert acquire(config)["episode_id"]==item["episode_id"]


def test_archive_crc_and_safety(config,tmp_path):
    path=tmp_path/"input.zip"
    with zipfile.ZipFile(path,"w") as z: z.write(config.source,"nested/sample.bag")
    result=acquire(replace(config,source=path))
    assert len(result["asset_manifest"]["assets"])==2
    assert result["bag_asset"]["sha256"]==sha256(config.source)
    unsafe=tmp_path/"unsafe.zip"
    with zipfile.ZipFile(unsafe,"w") as z: z.writestr("../bad.bag",b"bad")
    with pytest.raises(DataError,match="unsafe_archive"): acquire(replace(config,source=unsafe))


def test_source_hash_and_backend_gate(config):
    with pytest.raises(DataError,match="source_hash"): acquire(replace(config,expected_sha256="0"*64))
    with pytest.raises(ValueError,match="not_implemented"): local_path("tos://not-implemented/data")
    with pytest.raises(ValueError,match="not_implemented"): replace(config,stages={"alignment":True}).validate()


def test_pointcloud_layout_endian_padding():
    msg=cloud()
    expected=xyz_from_cloud(msg)
    assert len(expected)==3
    with pytest.raises(DataError,match="layout"): xyz_from_cloud(cloud(invalid=True))
    padded=np.zeros((2,32),np.uint8)
    xyz=np.array([[1,2,3],[4,5,6],[7,8,9],[10,11,12]],dtype=">f4")
    padded[0,:24]=np.frombuffer(xyz[:2].tobytes(),np.uint8)
    padded[1,:24]=np.frombuffer(xyz[2:].tobytes(),np.uint8)
    msg.height,msg.width,msg.row_step,msg.is_bigendian,msg.data=2,2,32,True,padded.ravel()
    assert np.array_equal(xyz_from_cloud(msg),xyz)


def test_unrelated_bad_definition_not_silently_decoded(config,tmp_path):
    store=get_typestore(Stores.ROS1_NOETIC)
    path=tmp_path/"custom_bad_digest.bag"
    with Writer(path) as writer:
        conn=writer.add_connection("/cloud_registered_no_point_filter","sensor_msgs/msg/PointCloud2",typestore=store)
        other=writer.add_connection("/custom_unused","std_msgs/msg/String",msgdef="string data\n",md5sum="0"*32)
        for i in range(4):
            m=cloud(i);writer.write(conn,10**9+i*10**8,store.serialize_ros1(m,m.__msgtype__))
        msg=store.types["std_msgs/msg/String"]("unused")
        writer.write(other,2*10**9,store.serialize_ros1(msg,msg.__msgtype__))
    c=replace(config,source=path)
    item=acquire(c)
    bad=next(t for t in item["acquisition_info"]["topics"] if t["topic"]=="/custom_unused")
    assert bad["definition_status"]=="mismatch" and bad["payload_decode"]=="not_performed"
    state=MineReviewWorkflow(c).run()
    assert state["processing_status"]=="succeeded" and state["training_eligible"] is False


@pytest.mark.parametrize("problem,reason",[("corrupt","bag_unreadable"),("topic","pointcloud_topic_missing"),
                                          ("layout","invalid_pointcloud_layout"),("frame","pointcloud_frame_changed")])
def test_rejected_sources_keep_failure_record(config,tmp_path,problem,reason):
    if problem=="corrupt":
        path=tmp_path/"corrupt.bag"; path.write_bytes(b"bad bag")
        config=replace(config,source=path)
    elif problem=="topic": config=replace(config,topic="/absent")
    else:
        path=make_bag(tmp_path/(problem+".bag"),invalid=problem=="layout",frame_change=problem=="frame")
        config=replace(config,source=path)
    flow=MineReviewWorkflow(config)
    with pytest.raises(DataError,match=reason): flow.run()
    state=read_json(flow.run_dir/"state.json")
    assert state["processing_status"]=="failed"
    assert read_json(flow.run_dir/"output"/"rejected.json")["is_valid"] is False
    with pytest.raises(DataError,match="terminal_run"): MineReviewWorkflow(config,flow.run_id).run()


def test_resume_reuses_checked_chunks_and_publication(config):
    first=MineReviewWorkflow(config)
    state=first.run(stop_after_chunks=1)
    assert state["processing_status"]=="interrupted"
    marker=first.run_dir/"checkpoint"/"chunk_0000"/"checkpoint.json"
    stamp=marker.stat().st_mtime_ns
    state=MineReviewWorkflow(config,first.run_id).run()
    assert state["processing_status"]=="succeeded" and state["lineage_status"]=="pending"
    assert marker.stat().st_mtime_ns==stamp
    assert state["chunks"][0]["reused"] is True
    target=local_path(state["manifest_uri"]).parent
    assert verify_files(target,config)["passed"]
    source_item=read_json(first.run_dir/"item.json")
    exported=json.loads((target/"items.jsonl").read_text().splitlines()[0])
    for key,value in source_item.items():
        assert exported[key]==value
    original=inventory(target)
    MineReviewWorkflow(config,first.run_id).run()
    assert inventory(target)==original
    # Source-independent integrity audit catches tampered products.
    (target/"frames"/"frame_0000.png").write_bytes(b"broken")
    with pytest.raises(ValueError): verify_files(target,config)


def test_resume_identity_and_bad_checkpoint(config):
    flow=MineReviewWorkflow(config); flow.run(stop_after_chunks=1)
    with pytest.raises(DataError,match="identity_mismatch"):
        MineReviewWorkflow(replace(config,span=30),flow.run_id).run()
    (flow.run_dir/"checkpoint"/"chunk_0000"/"chunk.npz").write_bytes(b"broken")
    state=MineReviewWorkflow(config,flow.run_id).run()
    assert state["chunks"][0]["reused"] is False
    new=MineReviewWorkflow(replace(config,span=30),parent_run_id=flow.run_id)
    changed=new.run()
    assert changed["run_id"]!=flow.run_id and changed["parent_run_id"]==flow.run_id


def test_keyboard_abort_is_terminal(config,monkeypatch):
    flow=MineReviewWorkflow(config)
    def interrupt(*args):raise KeyboardInterrupt()
    monkeypatch.setattr(flow,"render",interrupt)
    with pytest.raises(KeyboardInterrupt):flow.run()
    assert read_json(flow.run_dir/"state.json")["processing_status"]=="cancelled"
    assert read_json(flow.run_dir/"events/999-terminal.json")["eventType"]=="ABORT"
    with pytest.raises(DataError,match="terminal_run"):MineReviewWorkflow(config,flow.run_id).run()


def test_outbox_offline_replay_idempotency_and_sequence_recovery(tmp_path):
    state=dict(run_id=str(uuid.uuid4()),namespace="unit_only",job_name="job",input_dataset="input",
               code_sha256="a"*64,parameters={},schema_base_url="http://localhost/schemas",batch_id="unit",stage="start",processing_status="running")
    event=make_event(state,"START")
    box=Outbox(tmp_path/"outbox","http://127.0.0.1:1")
    path=box.enqueue(event)
    assert box.enqueue(event)==path and box.pending==1
    assert box.drain(attempts=1)["pending"]==1
    # Simulate stale sequence bookkeeping after event fsync.
    atomic_json(box.root/"sequence.json",{"next":0})
    second=box.enqueue(make_event(state,"RUNNING"))
    assert second.name.startswith("00000001-")
    events=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            events.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(201);self.end_headers()
        def log_message(self,*args): pass
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        recovered=Outbox(box.root,f"http://127.0.0.1:{server.server_port}")
        assert recovered.drain()["pending"]==0
        assert [e["eventType"] for e in events]==["START","RUNNING"]
        recovered.enqueue(event)
        assert recovered.pending==0
        assert recovered.drain()["delivered_now"]==0
    finally: server.shutdown();server.server_close()


@pytest.mark.skipif(os.environ.get("RUN_RAY_TEST")!="1",reason="explicit Ray integration test")
def test_real_ray_matches_serial(config):
    serial=MineReviewWorkflow(config).run()
    parallel=MineReviewWorkflow(replace(config,executor="ray")).run()
    p1,p2=[local_path(s["manifest_uri"]).parent for s in (serial,parallel)]
    with np.load(p1/"bev.npz") as a,np.load(p2/"bev.npz") as b:
        for k in a.files: assert np.array_equal(a[k],b[k],equal_nan=True)
    assert (p1/"frame_mapping.jsonl").read_bytes()==(p2/"frame_mapping.jsonl").read_bytes()

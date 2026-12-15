"""Real-bag acceptance against this project's real Marquez deployment.

Run on the H20 from the app directory. Never modifies raw data, old services,
or unrelated Docker projects. The report is persisted after every check.
"""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import quote
import uuid
import requests
import numpy as np
from video2data.common.storage.local import atomic_json, read_json, inventory, sha256, local_path
from video2data.common.lineage.client import query_run, Outbox, utc_now, make_event
from video2data.config import Config
from video2data.tasks.evaluation import verify_run, verify_lineage, require
from video2data.workflows.mine_rosbag_to_dataset.workflow import MineReviewWorkflow


def wait_api(endpoint):
    deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        try:
            if requests.get(endpoint+"/api/v1/namespaces",timeout=3).status_code==200:return
        except requests.RequestException:pass
        time.sleep(2)
    raise RuntimeError("marquez_readiness_timeout")


def published(state):return local_path(state["manifest_uri"]).parent


def fingerprints(path):
    return {r["path"]:{**r,"mtime_ns":(Path(path)/r["path"]).stat().st_mtime_ns} for r in inventory(path)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    parser.add_argument("--env-file",required=True)
    parser.add_argument("--report",required=True)
    args=parser.parse_args()
    c=Config.load(args.config)
    report={"started_at":utc_now(),"source_uri":c.source.as_uri(),"checks":[],"run_ids":[],"passed":False}
    def record(name,details):
        report["checks"].append({"name":name,"passed":True,"details":details,"at":utc_now()})
        atomic_json(args.report,report)
        print(name+": passed",flush=True)
    compose=["docker","compose","--env-file",args.env_file,"-f",str(Path(__file__).parent/"compose.yaml")]
    def control(action,*services):subprocess.run(compose+[action,*services],check=True,stdout=subprocess.DEVNULL)
    wait_api(c.endpoint)
    # Transport smoke records are visibly synthetic, in a separate namespace;
    # they must never be counted as a processed business sample.
    smoke_id=str(uuid.uuid4())
    smoke=dict(run_id=smoke_id,namespace="wfzf_service_smoke",job_name="service_smoke_only",
               input_dataset="synthetic_input",code_sha256="0"*64,parameters={},
               schema_base_url=c.schema_base_url,batch_id="service-smoke-only",stage="service_check",
               processing_status="running")
    smoke_box=Outbox(Path(args.report).parent/"service-smoke"/smoke_id,c.endpoint)
    smoke_box.enqueue(make_event(smoke,"START"))
    smoke.update(processing_status="succeeded",manifest_uri="urn:synthetic:service-smoke",manifest_sha256="0"*64)
    smoke_box.enqueue(make_event(smoke,"COMPLETE","synthetic_output"))
    require(smoke_box.drain()["pending"]==0,"smoke_delivery_failed")
    require(query_run(c.endpoint,smoke_id)["state"]=="COMPLETED","smoke_query_failed")
    control("restart","db","api")
    wait_api(c.endpoint)
    require(query_run(c.endpoint,smoke_id)["state"]=="COMPLETED","smoke_restart_lost_run")
    record("isolated_service_namespace_restart",{"namespace":"wfzf_service_smoke","run_id":smoke_id,"synthetic":True})
    source_before=sha256(c.source)
    main_flow=MineReviewWorkflow(c,batch_id="acceptance-ray")
    main_state=main_flow.run()
    require(main_state.get("poc_success"),"real_ray_run_not_verified")
    report["run_ids"].append(main_flow.run_id)
    record("real_bag_ray_and_lineage",{"run_id":main_flow.run_id,"verification":str(main_flow.run_dir/"reports/verification.json")})
    serial=MineReviewWorkflow(replace(c,executor="serial"),batch_id="acceptance-serial").run()
    require(serial.get("poc_success"),"serial_run_not_verified")
    report["run_ids"].append(serial["run_id"])
    a,b=published(main_state),published(serial)
    baseline_fingerprints=fingerprints(a)
    with np.load(a/"bev.npz",allow_pickle=False) as x,np.load(b/"bev.npz",allow_pickle=False) as y:
        for key in x.files:require(np.array_equal(x[key],y[key],equal_nan=True),"serial_ray_array_mismatch")
    for relative in ["frame_mapping.jsonl","preview.mp4"]+[f"frames/frame_{i:04d}.png" for i in range(c.max_frames)]:
        require(sha256(a/relative)==sha256(b/relative),"serial_ray_media_or_mapping_mismatch")
    record("serial_vs_two_ray_chunks",{"frames":c.max_frames,"array_and_mapping_and_media_equal":True})

    # Kill the driver with os._exit immediately after one durable chunk. This
    # leaves RUNNING state and bypasses finally; resume must use actual files.
    crash_config=replace(c,executor="serial")
    crash_id=str(uuid.uuid4())
    snapshot=Path(args.report).parent/("crash-config-"+crash_id+".json")
    atomic_json(snapshot,crash_config.snapshot())
    marker=Path(args.report).parent/("crash-run-"+crash_id+".json")
    code="""import os,sys
from video2data.config import Config
from video2data.workflows.mine_rosbag_to_dataset.workflow import MineReviewWorkflow
from video2data.common.storage.local import atomic_json
w=MineReviewWorkflow(Config.load(sys.argv[1]),batch_id='acceptance-hard-exit')
atomic_json(sys.argv[2],{'run_id':w.run_id})
w.interrupted=lambda results:os._exit(97)
w.run(stop_after_chunks=1)
"""
    process=subprocess.run([sys.executable,"-c",code,str(snapshot),str(marker)],capture_output=True)
    require(process.returncode==97,"fault_injection_did_not_exit")
    resume_id=read_json(marker)["run_id"]
    run_dir=c.root/"runs"/resume_id
    first=run_dir/"checkpoint/chunk_0000"
    before=fingerprints(first)
    require(read_json(run_dir/"state.json")["processing_status"]=="running","crash_not_nonterminal")
    resumed=MineReviewWorkflow(c,resume_id).run()
    require(resumed.get("poc_success"),"resume_not_verified")
    require(fingerprints(first)==before and resumed["chunks"][0]["reused"],"valid_checkpoint_was_overwritten")
    require(not resumed["chunks"][1]["reused"],"missing_chunk_was_not_computed")
    report["run_ids"].append(resume_id)
    record("hard_driver_exit_and_resume",{"run_id":resume_id,"first_chunk_unchanged":True,"missing_chunks_recomputed":1})

    control("stop","api")
    offline=None
    try:
        offline_flow=MineReviewWorkflow(c,batch_id="acceptance-marquez-offline")
        offline=offline_flow.run()
        require(offline["processing_status"]=="succeeded" and not offline["poc_success"],"offline_state_invalid")
        before=fingerprints(published(offline))
        require(Outbox(offline_flow.run_dir/"outbox",c.endpoint).pending>0,"offline_events_missing")
    finally:
        control("start","api")
        wait_api(c.endpoint)
    report["run_ids"].append(offline["run_id"])
    delivery=Outbox(offline_flow.run_dir/"outbox",c.endpoint).drain()
    verified=verify_run(c,offline_flow.run_dir)
    atomic_json(offline_flow.run_dir/"reports/verification.json",verified)
    require(delivery["pending"]==0 and verified["passed"],"offline_replay_not_verified")
    require(fingerprints(published(offline))==before,"replay_modified_products")
    state=read_json(offline_flow.run_dir/"state.json")
    state.update(poc_success=True,lineage_status="verified");atomic_json(offline_flow.run_dir/"state.json",state)
    record("marquez_outage_replay_only",{"run_id":offline["run_id"],"pending":0,"all_product_hashes_and_mtimes_unchanged":True})

    ns=quote(c.namespace,safe="")
    def catalog():
        result={}
        for kind in ("jobs","datasets"):
            response=requests.get(c.endpoint+f"/api/v1/namespaces/{ns}/{kind}",params={"limit":1000},timeout=10)
            response.raise_for_status(); result[kind]=sorted(x["name"] for x in response.json()[kind])
        return result
    before=catalog()
    complete=read_json(main_flow.run_dir/"events/999-complete.json")
    for _ in range(2):
        response=requests.post(c.endpoint+"/api/v1/lineage",json=complete,timeout=10);response.raise_for_status()
    require(catalog()==before,"duplicate_event_created_extra_objects")
    for rid in report["run_ids"]:require(query_run(c.endpoint,rid)["state"]=="COMPLETED","old_run_lost")
    record("duplicate_events_and_historical_runs",{"job_count":len(before["jobs"]),"dataset_count":len(before["datasets"]),"historical_runs":len(report["run_ids"])})

    changed=MineReviewWorkflow(replace(c,span=32),parent_run_id=main_flow.run_id,batch_id="acceptance-parameter-change").run()
    require(changed.get("poc_success") and changed["run_id"]!=main_flow.run_id,"parameter_change_not_versioned")
    require(not any(x["reused"] for x in changed["chunks"]),"wrong_checkpoint_reused")
    report["run_ids"].append(changed["run_id"])
    require(fingerprints(published(main_state))==baseline_fingerprints,"old_publication_changed")
    record("new_parameters_new_run_and_output",{"run_id":changed["run_id"],"parent_run_id":main_flow.run_id,"span":32})
    control("restart","db","api")
    wait_api(c.endpoint)
    for rid in report["run_ids"]:require(query_run(c.endpoint,rid)["state"]=="COMPLETED","restart_lost_run")
    record("postgres_and_services_restart_persistence",{"services":["db","api"],"checked_runs":report["run_ids"]})
    historical=[]
    for rid in report["run_ids"]:
        verification=verify_run(c,c.root/"runs"/rid)
        require(verification["passed"],"historical_run_independent_verification_failed")
        atomic_json(c.root/"runs"/rid/"reports/verification.json",verification)
        historical.append(rid)
    record("historical_run_and_dataset_version_recheck",{"verified_run_ids":historical})
    require(sha256(c.source)==source_before,"raw_source_modified")
    record("raw_source_unchanged",{"sha256":source_before})
    report.update(passed=True,completed_at=utc_now())
    atomic_json(args.report,report)


if __name__=="__main__":main()

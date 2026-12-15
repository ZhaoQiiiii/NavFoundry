import json
import pytest
import yaml
from video2data.common.storage.local import atomic_json
from video2data.tasks.evaluation.dataset_statistics.batch_report import summarize
from video2data.workflows.web_video_to_dataset import batch
from video2data.tests.test_run_config import sectioned_config, valid_config


def test_batch_report_does_not_count_pending_as_completed(tmp_path):
    atomic_json(tmp_path/'plan.json',{'root':str(tmp_path)})
    atomic_json(tmp_path/'jobs.json',{'jobs':[{'name':'source','root':str(tmp_path/'group'),'run_id':'missing','input_count':40}]})
    report=summarize(tmp_path/'plan.json')
    assert report['input_samples']==40 and report['published_samples']==0
    assert report['all_validated'] is False


def test_batch_report_accepts_unified_plan(tmp_path):
    config = valid_config()
    config.update(sectioned_config())
    config["run"]["work_root"] = str(tmp_path / "work")
    config["run"]["output_root"] = str(tmp_path / "out")
    plan_path = tmp_path / "site.yaml"
    plan_path.write_text(yaml.safe_dump(config, sort_keys=False))
    root = tmp_path / "batch"
    atomic_json(root / "jobs.json", {"jobs": [
        {"name": "source", "root": str(root / "group"),
         "run_id": "missing", "input_count": 40}]})
    report = summarize(plan_path)
    assert report["input_samples"] == 40
    assert report["all_validated"] is False


def test_cached_tartan_source_crc_checked_without_network(tmp_path):
    import zlib
    from video2data.tasks.acquisition.web_video_ingest import tartan_archive as a
    name='E/P000/image_lcam_front/000001_lcam_front.png';p=tmp_path/name;p.parent.mkdir(parents=True);p.write_bytes(b'raw')
    row=[0]*17;row[4]=0;row[7]=zlib.crc32(b'raw');row[8]=row[9]=3
    archive={'entries':{name:row},'url':'https://example.org/archive.zip','etag':'v1','size':100,'last_modified':None}
    class NeverNetwork:
        def get(self,*args):raise AssertionError('cache must not redownload')
    assert a.fetch_member(NeverNetwork(),archive,name,tmp_path)['bytes']==3
    p.write_bytes(b'bad')
    with pytest.raises(ValueError,match='INTEGRITY'):a.fetch_member(NeverNetwork(),archive,name,tmp_path)


def test_failed_verification_receipt_does_not_skip_stage_retry(
        tmp_path, monkeypatch):
    from video2data.workflows.web_video_to_dataset import workflow
    from video2data.common.storage.local import sha256
    cfg=tmp_path/'config.json';atomic_json(cfg,{})
    run=tmp_path/'runs/test'
    atomic_json(run/'stages/vipe.json',{'value':[]})
    atomic_json(run/'config.json',{})
    atomic_json(run/'reports/sequence_verification.json',
                {'processing_complete':False})
    calls=[]
    class Completed:
        returncode=0
        stdout='{"execution": "succeeded"}'
        stderr=''
    monkeypatch.setattr(batch.subprocess,'run',
                        lambda *a,**k: calls.append(1) or Completed())
    monkeypatch.setattr(workflow,'sequence_run_verification',
                        lambda *a,**k:{'processing_complete':False})
    assert batch.run_group({'name':'source','root':str(tmp_path),
                            'run_id':'test','config':str(cfg),
                            'config_sha256':sha256(cfg)},
                           stages=('vipe',)) is False
    assert len(calls) == 1


def test_failed_sequence_verification_is_not_success(tmp_path, monkeypatch):
    from video2data.workflows.web_video_to_dataset import workflow
    from video2data.common.storage.local import sha256
    cfg=tmp_path/'config.json';atomic_json(cfg,{})
    run=tmp_path/'runs/test'
    atomic_json(run/'stages/vipe.json',{'value':[]})
    atomic_json(run/'config.json',{})
    class Completed:
        returncode=0
        stdout='{"execution": "succeeded"}'
        stderr=''
    monkeypatch.setattr(batch.subprocess,'run',lambda *a,**k:Completed())
    monkeypatch.setattr(workflow,'sequence_run_verification',
                        lambda *a,**k:{'processing_complete':False})
    assert batch.run_group({'name':'source','root':str(tmp_path),'run_id':'test','config':str(cfg),
                            'config_sha256':sha256(cfg)}, stages=('vipe',)) is False


def test_unknown_dataset_does_not_report_an_empty_batch_as_success(tmp_path, monkeypatch):
    import sys
    atomic_json(tmp_path/'plan.json', {'root':str(tmp_path)})
    atomic_json(tmp_path/'jobs.json', {'jobs':[{'name':'auair'}]})
    monkeypatch.setattr(sys, 'argv', ['batch', 'run', '--plan', str(tmp_path/'plan.json'), '--dataset', 'typo'])
    with pytest.raises(SystemExit) as error: batch.main()
    assert error.value.code == 2
    assert not (tmp_path/'batch_summary.json').exists()

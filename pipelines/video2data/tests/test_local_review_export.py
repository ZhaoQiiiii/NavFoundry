from pathlib import Path

from video2data.common.storage.local import atomic_json,read_json,sha256
from video2data.tasks.evaluation.dataset_statistics.local_review_export import export
from video2data.tasks.evaluation.dataset_statistics.local_screening import save_review


def test_only_human_confirmation_changes_usable_list_and_freezes_new_version(tmp_path):
    source=tmp_path/'original.mp4';source.write_bytes(b'original-source-untouched')
    source_hash=sha256(source)
    rows=[dict(sample_id=s,source=dict(path=str(source),sha256=source_hash),pts=[0,1]) for s in ['keep','bad','unreviewed']]
    atomic_json(tmp_path/'input.json',dict(rows=rows))
    def review(s,label):
        return save_review(tmp_path,dict(sample_id=s,source_sha256=source_hash,label=label,
            confirmed_human=True,reviewer='isolated-test',issue_type='deformation',
            subject='object',notes='visible structural change',start=0,end=1))
    review('keep','normal');review('bad','anomaly')
    first=export(tmp_path);value=read_json(first)
    assert value['usable_sample_ids']==['keep']
    assert value['excluded_sample_ids']==['bad']
    assert value['rows'][2]['disposition']=='pending'
    assert not any(r['training_eligible'] for r in value['rows'])
    assert export(tmp_path)==first
    review('bad','uncertain');second=export(tmp_path)
    assert first!=second and read_json(first)==value
    assert read_json(second)['excluded_sample_ids']==[]
    assert sha256(source)==source_hash

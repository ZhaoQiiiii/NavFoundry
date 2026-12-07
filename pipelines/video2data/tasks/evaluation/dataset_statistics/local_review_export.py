"""仅按真实人工记录生成不可变处置清单；不删除媒体，不宣称训练准入。"""
import argparse
from pathlib import Path
from video2data.common.storage.local import atomic_json,digest,locked,read_json,sha256
from .local_screening import labels

def export(root):
    root=Path(root);cfg=read_json(root/'input.json');human=labels(root);rows=[]
    for sample in cfg['rows']:
        review=human.get(sample['sample_id']);label=review['label'] if review else 'unreviewed'
        if review and review['source_sha256']!=sample['source']['sha256']:raise ValueError('review_hash_mismatch')
        rows.append(dict(sample_id=sample['sample_id'],source=sample['source'],review_id=review['review_id'] if review else None,
            disposition={'normal':'keep','anomaly':'exclude','uncertain':'pending','unreviewed':'pending'}[label],training_eligible=False))
    data=dict(purpose='review',input_sha256=sha256(root/'input.json'),rows=rows,
        usable_sample_ids=[r['sample_id'] for r in rows if r['disposition']=='keep'],
        excluded_sample_ids=[r['sample_id'] for r in rows if r['disposition']=='exclude'],
        rule='Only human-confirmed physical anomalies are excluded; source files remain unchanged.')
    version=digest(data);path=root/'review_exports'/version/'manifest.json'
    with locked(root/'.review-export.lock'):
        if path.exists():
            if read_json(path)!=data:raise ValueError('frozen_export_changed')
        else:atomic_json(path,data)
    return path

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);a=p.parse_args();print(export(a.root))

"""局部证据实验评估。历史宽泛人标不自动成为本轮物理异常标签。"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import uuid
from video2data.common.storage.local import atomic_json, locked, read_json

PHYSICAL_TYPES={'appearance_disappearance','object_drift','deformation','penetration','scene_change'}
TYPE_MAP={'spontaneous_appearance':'appearance_disappearance','spontaneous_disappearance':'appearance_disappearance',
          'fixed_object_drift':'object_drift','shape_change':'deformation','solid_penetration':'penetration','scene_discontinuity':'scene_change'}


def summarize(results):
    findings=[f for r in results if r.get('execution')=='succeeded' for f in r['judgment'].get('findings',[])]
    candidates=[f for f in findings if f['physical_status'] in {'anomaly','uncertain'} and f['phenomenon'] not in {'optical_distortion','blur','camera_jitter','entity_present','ordinary_motion','image_motion_only'}]
    quality=[f for f in findings if f['phenomenon'] in {'optical_distortion','blur','camera_jitter'}]
    incomplete=any(r.get('execution')!='succeeded' for r in results) or not results
    status='candidate' if candidates else 'incomplete' if incomplete else 'not_detected'
    return dict(status=status,candidates=candidates,quality_observations=quality,execution_complete=not incomplete,
        raw_anomalies=sum(f.get('reported_physical_status',f['physical_status'])=='anomaly' for f in findings),
        postprocessing_changes=sum(f.get('reported_physical_status',f['physical_status'])!=f['physical_status'] for f in findings),
        seconds=sum(r.get('seconds',0) for r in results),human_review='unreviewed',training_eligible=False)


def labels(root):
    records={}
    for p in sorted((Path(root)/'reviews').glob('*.json')):
        row=read_json(p);records[row['sample_id']]=row
    return records


def save_review(root,record):
    root=Path(root);cfg=read_json(root/'input.json');sample=next((r for r in cfg['rows'] if r['sample_id']==record.get('sample_id')),None)
    if not sample or record.get('source_sha256')!=sample['source']['sha256']:raise ValueError('review_source_mismatch')
    if record.get('label') not in {'anomaly','normal','uncertain'}:raise ValueError('invalid_review_label')
    if record.get('confirmed_human') is not True or not str(record.get('reviewer','')).strip():raise ValueError('human_identity_required')
    for field in ['reviewer','subject','notes']:
        if len(str(record.get(field,'')))>2000:raise ValueError('review_text_too_long')
    if record['label']=='anomaly':
        if record.get('issue_type') not in PHYSICAL_TYPES:raise ValueError('physical_type_required')
        if not record.get('subject') or not record.get('notes'):raise ValueError('review_evidence_required')
        if not all(type(record.get(k)) in {int,float} for k in ['start','end']):raise ValueError('review_time_required')
        if not 0<=record['start']<=record['end']<=sample['pts'][-1]+.2:raise ValueError('review_time_outside_source')
    value={k:record.get(k) for k in ['sample_id','source_sha256','label','reviewer','subject','issue_type','notes','start','end','model_results_seen','localization_correct']}
    # 失效归因由复核者给出，不能从“是否命中”直接猜出观察/解释哪一步错了。
    diagnoses=record.get('arm_diagnosis',{})
    allowed={'not_reviewed','no_error','localization_failed','not_observed','wrong_explanation','postprocessing_changed','insufficient_evidence'}
    if any(k not in {'A','B','C','D'} or v not in allowed for k,v in diagnoses.items()):raise ValueError('invalid_diagnosis')
    value['arm_diagnosis']=diagnoses
    value.update(confirmed_human=True,review_id=str(uuid.uuid4()),created_at=datetime.now(timezone.utc).isoformat())
    with locked(root/'.review.lock'):
        atomic_json(root/'reviews'/(value['created_at'].replace(':','-')+'_'+value['review_id']+'.json'),value)
    return value


def metrics(rows,reviews,arm):
    counts=Counter();agreements=0;locations=0;diagnoses=Counter()
    for row in rows:
        h=reviews.get(row['sample_id']);s=row.get('arms',{}).get(arm,{})
        if not h:counts['unreviewed']+=1;continue
        diagnoses[h.get('arm_diagnosis',{}).get(arm,'not_reviewed')]+=1
        if h['source_sha256']!=row['source_sha256']:raise ValueError('human_label_source_changed')
        if h['label']=='uncertain':counts['human_uncertain']+=1;continue
        if not s.get('execution_complete'):counts['execution_incomplete']+=1;continue
        positive=h['label']=='anomaly';pred=s['status']=='candidate'
        counts['tp' if positive and pred else 'fn' if positive else 'fp' if pred else 'tn']+=1
        if positive and pred:
            agreements+=any(TYPE_MAP.get(f['phenomenon'])==h['issue_type'] for f in s.get('candidates',[]))
        if h.get('localization_correct') is False:locations+=1
    def ratio(a,b):return a/b if b else None
    tp,fn,fp,tn=[counts[k] for k in ['tp','fn','fp','tn']]
    return dict(counts=dict(counts),recall=ratio(tp,tp+fn),false_positive_rate=ratio(fp,fp+tn),precision=ratio(tp,tp+fp),
        reason_agreement_count=agreements,localization_errors_confirmed=locations,failure_diagnosis=dict(diagnoses),
        scope='本抽样组人工确认结果，不外推全体360条',eligible_positive=tp+fn,eligible_negative=fp+tn)


def evaluate(rows,reviews,arm):
    dev=metrics([r for r in rows if r['cohort']=='development'],reviews,arm)
    hold=[r for r in rows if r['cohort']=='holdout'];held=metrics(hold,reviews,arm)
    strata={s:metrics([r for r in hold if r['stratum']==s],reviews,arm) for s in ['historical_suspect','other']}
    enough=held['eligible_positive']>=10 and held['eligible_negative']>=20
    complete=not any(held['counts'].get(k,0) for k in ['unreviewed','execution_incomplete'])
    passed=bool(enough and complete and held['recall']>=.8 and held['false_positive_rate']<=.25)
    return dict(arm=arm,development=dev,holdout=held,holdout_strata=strata,full_batch_allowed=passed,
        requirement=dict(recall=.8,max_false_positive_rate=.25,min_positive=10,min_negative=20),
        reason='passed' if passed else 'human_labels_or_validated_performance_insufficient',accuracy=None)

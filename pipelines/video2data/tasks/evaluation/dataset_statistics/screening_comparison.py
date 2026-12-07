"""同批版本对照：统计判定变化；没有人工标签时不计算准确率。

只读已有回答，不调用模型、不修改旧判定。原回答任一轮报异常、通过证据
门槛的任一轮报异常、最终合并报异常，分别计数，便于区分算法与规则影响。
"""
import argparse
from collections import Counter
from pathlib import Path
from video2data.common.storage.local import read_json, atomic_json, sha256


def identity(rows):
    ids = [r['sample_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate_sample_id')
    return {r['sample_id']: r['source']['sha256'] for r in rows}


def labelled_metrics(rows, labels, version):
    """复核状态是弃权，单列；不把它悄悄当成正常或从正例分母消失。"""
    counts = Counter(tp=0, fp=0, tn=0, fn=0, review_positive=0, review_negative=0, pending=0)
    lookup = {r['sample_id']: r for r in rows}
    for sid, truth in labels.items():
        result = lookup[sid][version]
        if not result['complete']:
            counts['pending'] += 1
        elif result['status'] == 'review':
            counts['review_positive' if truth else 'review_negative'] += 1
        elif result['status'] == 'abnormal':
            counts['tp' if truth else 'fp'] += 1
        elif result['status'] == 'no_visible_anomaly':
            counts['fn' if truth else 'tn'] += 1
        else:
            raise ValueError('unknown_complete_status')
    decided = sum(counts[k] for k in ('tp', 'fp', 'tn', 'fn'))
    positives = counts['tp'] + counts['fn'] + counts['review_positive']
    ratio = lambda a, b: a / b if b else None
    return dict(counts=counts, labelled=len(labels),
                precision=ratio(counts['tp'], counts['tp'] + counts['fp']),
                recall_confirmed=ratio(counts['tp'], positives),
                recall_including_review=ratio(counts['tp'] + counts['review_positive'], positives),
                accuracy_on_decided=ratio(counts['tp'] + counts['tn'], decided),
                decision_coverage=ratio(decided, len(labels)),
                scope='人工已标且该版本已返回的样本；不是全体360条的准确率')


def evaluate(index, labels=None):
    rows = index['rows']; common = [r for r in rows if r['old_screening']['complete'] and r['new_screening']['complete']]
    transitions = Counter((r['old_screening']['status'], r['new_screening']['status']) for r in common)
    previously_flagged = [r['sample_id'] for r in common if r['old_screening']['status'] == 'abnormal' and r['new_screening']['status'] != 'abnormal']
    suppressed = [r['sample_id'] for r in common if r['new_screening']['raw_positive_lanes'] and r['new_screening']['status'] != 'abnormal']
    accepted = {}; invalid = []; entries = (labels or {}).get('rows', [])
    frequencies = Counter(r.get('sample_id') for r in entries)
    lookup = {r['sample_id']: r for r in rows}
    for label in entries:
        sid = label.get('sample_id'); source = lookup.get(sid)
        # 模板空值、AI复看、意图不符均不能自动变成物理异常真值。
        if label.get('physical_anomaly') is None:
            continue
        if (not source or frequencies[sid] != 1 or type(label['physical_anomaly']) is not bool
                or label.get('source_sha256') != source['source_sha256']
                or label.get('reviewer_type') != 'human' or not label.get('reviewed_by')
                or not label.get('reason')):
            invalid.append(sid); continue
        accepted[sid] = label['physical_anomaly']
    return dict(expected=index['expected'],same_finished_samples=len(common),
                old_counts=dict(Counter(r['old_screening']['status'] for r in rows)),
                new_counts=dict(Counter(r['new_screening']['status'] for r in rows)),
                transitions=[dict(old=a,new=b,count=n) for (a,b),n in sorted(transitions.items())],
                old_flagged_now_not_flagged=previously_flagged,raw_positive_suppressed=suppressed,
                same_answers_rule_counts=dict(
                    raw_any=sum(bool(r['new_screening']['raw_positive_lanes']) for r in common),
                    evidence_any=sum(bool(r['new_screening']['gated_positive_lanes']) for r in common),
                    actual_final=sum(r['new_screening']['status']=='abnormal' for r in common)),
                human_labels=len(accepted),invalid_label_ids=invalid,
                metrics={v:labelled_metrics(rows,accepted,v) for v in ('old_screening','new_screening')},
                as_of=index['updated_at'],
                limits=['仅两版均查完的样本参与判定变化比较；待跑、失败不能算正常。',
                        '同一原回答的规则重算不等于新一轮模型实验；不是Prompt单变量比较。',
                        '意图不符、任务未完成与物理生成异常分开记录。',
                        '未确认人工标签前，不宣称新版本更好或给出全体准确率。'])


def report(root, output=None, label_file=None):
    root=Path(root);cfg=read_json(root/'input.json');index=read_json(root/'index.json')
    sources=[Path(cfg[k]) for k in ('old_screening_root','new_screening_root')]
    identities=[identity(read_json(p/'input.json')['rows']) for p in sources]
    if not identities[0] == identities[1] == identity(cfg['rows']):
        raise ValueError('comparison_corpus_changed')
    if {r['sample_id']:r['source_sha256'] for r in index['rows']} != identities[0]:
        raise ValueError('comparison_index_source_changed')
    labels=read_json(label_file) if label_file else None
    result=evaluate(index,labels)
    result['inputs']=[dict(path=str(p/'input.json'),sha256=sha256(p/'input.json')) for p in sources]
    result['verified_same_sources']=True
    result['operator_sha256']=sha256(Path(__file__))
    result['independent_acceptance']={name:(read_json(p/'verification.json').get('passed',False) if (p/'verification.json').exists() else None)
                                      for name,p in zip(('old','new'),sources)}
    if output:
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        atomic_json(output/'evaluation.json',result)
        template=output/'manual_labels.template.json'
        if not template.exists():
            atomic_json(template,dict(rows=[dict(sample_id=r['sample_id'],source_sha256=r['source_sha256'],
                 physical_anomaly=None,task_match=None,reviewer_type=None,reviewed_by=None,reason=None)
                 for r in index['rows']]))
    return result


def main():
    import json
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);p.add_argument('--labels')
    a=p.parse_args();r=report(a.root,a.output,a.labels)
    print(json.dumps({k:r[k] for k in ('expected','same_finished_samples','verified_same_sources','human_labels','same_answers_rule_counts')},ensure_ascii=False))

if __name__=='__main__':main()

"""人标分类实验的汇总；不把类别出现率当物理筛查准确率。"""
from collections import Counter
from .visual_criteria import EXCLUDED, select_rows


def compare(row,results):
    findings=[f for r in results.values() if r.get('execution')=='succeeded' for f in r['judgment']['findings']]
    incomplete=any(results.get(l,{}).get('execution')!='succeeded' for l in ('presence','motion','stability'))
    not_started=all(results.get(l,{}).get('execution') in {None,'not_executed'} for l in ('presence','motion','stability'))
    status='未执行' if not_started else '异常候选' if any(f['physical_status']=='anomaly' for f in findings) else '未完成' if incomplete else '待确认' if any(f['physical_status']=='uncertain' for f in findings) else '未检出明显异常'
    return dict(physical_result=status,fact_comparison=[],human_review='未复核',training_eligible=False,
                category_observations=sorted({f['category'] for f in findings}),
                disposition='reject_candidate' if status=='异常候选' else 'review' if status in {'待确认','未完成','未执行'} else 'keep_candidate')


def evaluate(rows):
    return dict(total=len(rows),physical_counts=dict(Counter(r['physical_result'] for r in rows)),
        human_cohorts=dict(Counter(r.get('evaluation_cohort','unknown') for r in rows)),
        accuracy=None,recall=None,limitation='分类与人标一致；物理异常需复核。未检出不等于物理正确，所有原视频保留。')

"""把历史人标与冻结的筛查结果对齐，只读评估，不改模型判定。

人标的“无关无人机/首图不对”不是物理异常真值。本算子测的是：去掉
指令原因后，人标有问题的视频是否进了模型候选列表；不把选中同一视频
当作诊断原因正确。只有指令问题或未写原因的记录不冒充正常负例。
"""
import argparse
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from video2data.shared.storage.local import atomic_json, read_json, sha256

INSTRUCTION = 'instruction_not_followed'
COHORT_NAMES = {
    'positive': '人标有其他问题', 'negative': '人标正常',
    'instruction_only': '仅指令问题，不计入本次指标', 'missing_reason': '问题未写原因，暂不计入',
}
CATEGORY_NAMES = {
    'unrelated_drone': '出现无关无人机', 'incorrect_initial_image': '初始图像不对',
    'object_movement': '目标物体移动', 'unrelated_non_drone': '出现其他无关物体',
    '__custom': '自填：画面视角抖动',
}


class FeedbackHTML(HTMLParser):
    """只读取内嵌 JSON，不执行 HTML 或其中的脚本。"""
    def __init__(self):
        super().__init__(); self.active = False; self.parts = []; self.matches = 0

    def handle_starttag(self, tag, attrs):
        if tag == 'script' and dict(attrs).get('id') == 'feedback-data':
            self.active = True; self.matches += 1

    def handle_endtag(self, tag):
        if tag == 'script': self.active = False

    def handle_data(self, text):
        if self.active: self.parts.append(text)


def read_feedback(path):
    import json
    p = Path(path)
    if p.suffix.lower() != '.html': return read_json(p)
    parser = FeedbackHTML(); parser.feed(p.read_text())
    if parser.matches != 1: raise ValueError('feedback_script_missing_or_duplicate')
    return json.loads(''.join(parser.parts))


def unique_rows(rows):
    lookup = {r['sample_id']: r for r in rows}
    if len(lookup) != len(rows): raise ValueError('duplicate_sample_id')
    return lookup


def classify(row):
    reasons = [x for x in row.get('issue_types', []) if x != INSTRUCTION]
    if row.get('custom_reason', '').strip(): reasons.append('__custom')
    if row['status'] == 'ok':
        if row.get('issue_types') or row.get('custom_reason'): raise ValueError('conflicting_human_label')
        return 'negative', []
    if row['status'] != 'problem': raise ValueError('unsupported_human_status')
    if reasons: return 'positive', list(dict.fromkeys(reasons))
    return ('instruction_only' if INSTRUCTION in row.get('issue_types', []) else 'missing_reason'), []


def prediction(row):
    if not row.get('all_checks_complete'): return 'pending'
    status = row['status']
    if status not in {'abnormal', 'review', 'no_visible_anomaly'}: raise ValueError('unknown_model_status')
    return status


def compare(feedback, old, new):
    human = unique_rows(feedback['videos']); models = {'old': unique_rows(old['rows']), 'new': unique_rows(new['rows'])}
    if len(human) != feedback['total'] or any(set(m) != set(human) for m in models.values()):
        raise ValueError('corpus_ids_mismatch')
    if dict(Counter(r['status'] for r in human.values())) != {k:v for k,v in feedback['statuses'].items() if v}:
        raise ValueError('human_summary_mismatch')
    rows = []
    for sid, h in human.items():
        a, b = models['old'][sid], models['new'][sid]
        # 人标附件没有原视频的完整 SHA；这里只能核对 ID 和原始文件名。
        # 两版模型之间另外核对完整源 SHA，不把文件名后缀当内容哈希。
        if not a.get('source_sha256') or a['source_sha256'] != b.get('source_sha256'):
            raise ValueError('model_source_hash_mismatch')
        if any(Path(m[sid]['source_path']).name != Path(h['video_path']).name for m in models.values()):
            raise ValueError('feedback_filename_mismatch')
        cohort, reasons = classify(h)
        rows.append(dict(sample_id=sid, task=h.get('task_name', h.get('task')), cohort=cohort,
                         cohort_label=COHORT_NAMES[cohort], human_status=h['status'],
                         original_reasons=h.get('issue_labels', []), retained_reason_codes=reasons,
                         retained_reasons=[h.get('custom_reason') if x == '__custom' else CATEGORY_NAMES.get(x, x) for x in reasons],
                         custom_reason=h.get('custom_reason', ''), source_sha256=a['source_sha256'],
                         source_filename=Path(h['video_path']).name,
                         predictions={v:prediction(m[sid]) for v,m in models.items()},
                         abnormal_lanes={v:m[sid].get('abnormal_lanes', []) for v,m in models.items()},
                         reason_agreement='not_adjudicated'))
    cohorts = dict(Counter(r['cohort'] for r in rows)); metrics = {}
    for version in models:
        table = {c:dict(Counter(r['predictions'][version] for r in rows if r['cohort']==c)) for c in COHORT_NAMES}
        positive, negative = table['positive'], table['negative']
        tp = positive.get('abnormal', 0); fp = negative.get('abnormal', 0)
        reviewed = positive.get('review', 0)
        ratio = lambda a,b: a/b if b else None
        metrics[version] = dict(cohort_predictions=table,
            hit=tp, missed=positive.get('no_visible_anomaly',0), positive_review=reviewed,
            negative_flagged=fp, negative_review=negative.get('review',0),
            recall=ratio(tp,cohorts.get('positive',0)),
            recall_including_review=ratio(tp+reviewed,cohorts.get('positive',0)),
            flagged_agreement=ratio(tp,tp+fp),
            flagged_excluded=sum(table[c].get('abnormal',0) for c in ('instruction_only','missing_reason')),
            pending=sum(t.get('pending',0) for t in table.values()))
    categories=[]
    for code in sorted({c for r in rows for c in r['retained_reason_codes']}):
        group=[r for r in rows if code in r['retained_reason_codes']]
        categories.append(dict(code=code,label=CATEGORY_NAMES.get(code,code),total=len(group),
            versions={v:dict(Counter(r['predictions'][v] for r in group)) for v in models},
            sample_ids=[r['sample_id'] for r in group]))
    return dict(schema_version='historical-human-feedback-v1',total=len(rows),
        reviewer=feedback['reviewer'],human_exported_at=feedback['exported_at'],
        human_source_file=feedback['source_file'],cohorts=cohorts,metrics=metrics,categories=categories,rows=rows,
        identity=dict(sample_id_and_filename_matches=len(rows),model_sha256_matches=len(rows),
                      human_full_video_hash_available=False),
        scope='去掉指令原因后的历史人标视频级命中；不是物理异常准确率，也没有核实每条诊断原因。',
        limits=[
            '混合标签保留其他原因；仅指令问题和原因空白的记录不算正常负例。',
            '人工正常与模型异常冲突的记录只记为标签不一致，需回看片段确认谁对。',
            '无关物体、首图不对与突然生成/物理异常不是同一概念；命中视频不等于原因一致。',
            '历史人标未覆盖后来指出的所有问题：木架曾标正常，环绕盒子仅标指令不符。',
            '附件没有完整源视频哈希；以样本 ID 和文件名对齐，两版模型之间另核对完整 SHA-256。',
        ])


def normalize_index(index):
    """早期版本使用 retain/review/reject，显式转换用于只读比较。"""
    import copy
    normalized=copy.deepcopy(index)
    for row in normalized['rows']:
        if 'disposition' in row and 'all_checks_complete' not in row:
            row['all_checks_complete']=row['execution']=='succeeded'
            row['status']={'retain':'no_visible_anomaly','review':'review','reject':'abnormal'}[row['disposition']]
    return normalized


def run(feedback_path, stats_path, old_path, new_path, output, alternatives=None):
    feedback = read_feedback(feedback_path); stats = read_json(stats_path)
    for key,value in stats.items():
        if feedback.get(key) != value: raise ValueError(f'html_statistics_disagree:{key}')
    result = compare(feedback,read_json(old_path),read_json(new_path))
    result['provenance'] = {name:dict(file=Path(p).name,sha256=sha256(Path(p))) for name,p in
        [('human_html',feedback_path),('human_statistics',stats_path),('old_index',old_path),('new_index',new_path)]}
    result['operator_sha256'] = sha256(Path(__file__))
    versions=[dict(name='旧完整版 V3',key='old',path=str(old_path),metrics=result['metrics']['old']),
              dict(name='新版证据复查 V6',key='new',path=str(new_path),metrics=result['metrics']['new'])]
    for name,path in (alternatives or {}).items():
        index=read_json(path)
        # 小规模试跑和未完成的全量批次不能和完整 360 条争排名。
        if not index.get('finished'): raise ValueError('alternative_not_finished')
        compared=compare(feedback,normalize_index(index),read_json(old_path))
        metric=compared['metrics']['old']
        if metric['pending']: raise ValueError('alternative_has_pending')
        versions.append(dict(name=name,key=name,path=str(path),metrics=metric))
        result['provenance'][name]=dict(file=Path(path).name,sha256=sha256(Path(path)))
    # 本次选择优先找回已标问题，同时展示正常视频被列入异常的代价。
    eligible=[v for v in versions if not v['metrics']['pending']]
    best=max(eligible,key=lambda v:(v['metrics']['recall_including_review'] or 0,
                                  v['metrics']['recall'] or 0,-v['metrics']['negative_flagged'])) if eligible else None
    result['version_selection']=dict(versions=versions,recommended_key=best['key'] if best else None,
        recommended_name=best['name'] if best else None,
        criterion='优先找回人标问题视频，同时保留正常视频被列入异常的数量；不是综合准确率排名。',
        limitation='仅作为后续迭代基线；没有一个版本已覆盖这份人标的全部问题类型。')
    atomic_json(Path(output),result)
    return result


def main():
    import json
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('feedback','statistics','old','new','output'): p.add_argument('--'+arg,required=True)
    p.add_argument('--alternative',action='append',default=[],help='可重复：名称=/path/to/index.json')
    a=p.parse_args();alternatives=dict(value.split('=',1) for value in a.alternative)
    r=run(a.feedback,a.statistics,a.old,a.new,a.output,alternatives)
    print(json.dumps({k:r[k] for k in ('total','cohorts','metrics')},ensure_ascii=False))

if __name__ == '__main__':main()

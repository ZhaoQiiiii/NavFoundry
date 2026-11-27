"""画面指标和旧人标逐项对照；不把问题样本的命中比例叫全批准确率。"""
from collections import Counter

EXCLUDED = {"instruction_not_followed", "incorrect_initial_image"}
REASON_ROUTE = {"object_movement": "motion", "unrelated_drone": "presence", "unrelated_non_drone": "presence", "__custom": "stability"}


def select_rows(rows):
    """全部视频都重跑，只排除两项评估口径；混合标签保留其他原因。"""
    selected = []
    for original in rows:
        reasons = [r for r in original.get("retained_reason_codes", []) if r not in EXCLUDED]
        row = dict(original, evaluated_reasons=reasons,
                   evaluation_cohort="positive" if reasons else "negative" if original.get("cohort") == "negative" else "excluded")
        selected.append(row)
    if len({r["sample_id"] for r in selected}) != len(selected):
        raise ValueError("duplicate_sample_id")
    return selected


def compare(row, results):
    """实体出现/运动事实与物理错误是两列；事实相符不是人标原因的自动确认。"""
    facts = []
    for reason in row["evaluated_reasons"]:
        lane = REASON_ROUTE.get(reason)
        result = results.get(lane, {})
        found = None
        if result.get("execution") == "succeeded":
            judgment = result["judgment"]
            kinds = {f["kind"] for f in judgment["findings"]}
            allowed = {"object_movement": {"relative_object_motion"}, "unrelated_drone": {"independent_drone", "camera_body_or_propeller"},
                       "unrelated_non_drone": {"foreground_mechanical_part"}, "__custom": {"camera_jitter"}}
            found = True if kinds & allowed.get(reason, set()) else (None if judgment["metric_status"] == "uncertain" else False)
        facts.append(dict(human_reason=reason, lane=lane, observed_related_fact=found,
                          scope="事实是否被记录；不等于确认无关、物理违规或人标正确"))
    findings = [f for r in results.values() if r.get("execution") == "succeeded" for f in r["judgment"]["findings"]]
    incomplete = any(results.get(l, {}).get("execution") != "succeeded" for l in ("presence", "motion", "stability"))
    physical = "异常候选" if any(f["physical_status"] == "anomaly" for f in findings) else (
        "未完成" if incomplete else "待确认" if any(f["physical_status"] == "uncertain" for f in findings) else "未检出明显异常")
    return dict(fact_comparison=facts, physical_result=physical, human_review="未复核", training_eligible=False)


def evaluate(rows):
    counts = Counter(r["physical_result"] for r in rows)
    facts = [f for r in rows for f in r["fact_comparison"]]
    return dict(total=len(rows), human_cohorts=dict(Counter(r.get("evaluation_cohort", "unknown") for r in rows)),
                physical_counts=dict(counts), facts_observed=sum(f["observed_related_fact"] is True for f in facts),
                facts_not_observed=sum(f["observed_related_fact"] is False for f in facts),
                facts_pending=sum(f["observed_related_fact"] is None for f in facts),
                accuracy=None, recall=None,
                limitation="360条都检查；仅指令或初始图像问题及缺少原因的记录不作正常负例。实体/运动事实命中不等于物理异常正确，后者仍需人工复核。")

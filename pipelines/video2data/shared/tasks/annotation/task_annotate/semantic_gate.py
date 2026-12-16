"""规则复核层：检查模型的独立描述、最终判断和证据有没有互相打架。

例如描述疑似穿过物体，结论却说成功绕过，不能直接放行。
assess 保留原始模型响应，另给 effective_decision 和问题码。
这是保守的筛选规则，不是碰撞检测真值，也不能替代人工看片。
"""
import json
import re
from video2data.shared.storage.local import digest

VERSION = "semantic-conflict-guard-1.0.1"


def requirements(reference):
    if not isinstance(reference, str):
        reference = json.dumps(reference, ensure_ascii=False) if reference else ""
    parts = [p.strip() for p in re.split(r"[，,；;。\n]+", reference) if p.strip()]
    return [{"id": f"R{i+1}", "text": p} for i, p in enumerate(parts)]


def risk_matches(text):
    """Bounded lexical warning; absence of a hit is NOT evidence of correctness."""
    hits = []
    patterns = {
        "solid_passage_claim": r"穿模|穿透|穿入|(?:穿过|穿越)[^，。；;\n]{0,28}(?:柱子|石柱|柱体|墙体|墙壁|木箱|箱体)|(?:pass|go|move)[a-z ]{0,12}through (?:a |the )?(?:solid |stone )?(?:pillar|wall|box)",
        "object_motion_claim": r"(?:柱子|石柱|柱体|墙体|木箱|箱体|障碍物|物体)[^，。；;\n]{0,8}(?:自动移动|平移|漂移|消失|变形)|物体碰撞",
    }
    for clause in re.split(r"[，。；;\n]+", text):
        for code, pattern in patterns.items():
            for match in re.finditer(pattern, clause, re.I):
                prefix = clause[max(0, match.start()-12):match.start()]
                # Uncertainty is not a negation and must still raise review.
                negated = re.search(r"(?:没有|未见|未发现|不存在|并未|未发生|无明显|不是|并非|没有发生|没有出现|no |not |without )[^，。；;]{0,5}$", prefix, re.I)
                if not negated:
                    hits.append({"code": code, "text": clause.strip()})
    return hits


def assess(record, reference):
    """从原观察、指令要求、模型检查和证据范围生成保守的有效结论。
    不改原模型结论；信息不足或冲突单独标记，交给复核页面展示。
    """
    observation = record.get("observation") or {}
    comparison = record.get("comparison") or {}
    original = comparison.get("decision", "uncertain")
    ids = [e["source_frame_index"] for e in record.get("evidence", [])]
    findings = []

    def flag(code, message, evidence=None):
        findings.append(dict(code=code, message=message, evidence=evidence or []))

    if record.get("execution") != "succeeded" or original not in {"consistent", "inconsistent", "uncertain"}:
        flag("model_result_unavailable", "模型未成功返回有效结果。")
    descriptions = [observation.get("caption", ""), observation.get("scene", ""), observation.get("short_caption", ""), observation.get("completion", ""), *observation.get("visible_actions", [])]
    risks = risk_matches("；".join(descriptions))
    through = [r for r in risks if r["code"] == "solid_passage_claim"]
    if through:
        flag("solid_passage_claim", "独立描述包含穿过实体或穿模的说法，需要核对画面，不能直接采信第二次的相符结论。", through)
        if original == "consistent":
            flag("cross_stage_motion_conflict", "独立描述与指令比对结论存在冲突，保留两份原文，转人工复核。", through)
    moving = [r for r in risks if r["code"] == "object_motion_claim"]
    if moving and original == "consistent":
        flag("object_motion_conflict", "独立描述提到物体移动或变形，不能直接解释为相机绕行。", moving)
    anomalies = [x for x in observation.get("anomalies", []) if x.strip().lower() not in {"", "无", "无异常", "none", "unknown", "未见明显异常"}]
    if anomalies:
        flag("observation_anomaly", "独立描述报告了异常，需核对其是否影响任务判断。", anomalies)

    checks = comparison.get("checks")
    expected = {r["id"] for r in (record.get('reference_requirements') or requirements(reference))}
    if not isinstance(checks, dict):
        flag("semantic_crosscheck_missing", "旧版返回未逐项核对指令，也未明确判断前后描述是否一致。")
    else:
        if checks.get("observation_consistency") != "supported":
            flag("cross_stage_check_unresolved", "模型没有确认独立描述和最终判断相互支持。")
        rows = checks.get("requirements", [])
        if not isinstance(rows, list) or not expected or any(not isinstance(r, dict) for r in rows):
            flag("requirement_checks_invalid", "指令逐项检查缺失或格式错误。")
        else:
            seen = [r.get("id") for r in rows]
            if any(not isinstance(i,str) for i in seen) or len(set(seen)) != len(seen) or set(seen) != expected:
                flag("requirement_coverage_missing", "没有覆盖本片段收到的全部指令要求。")
            for r in rows:
                frames = r.get("evidence_frames", [])
                if r.get("status") != "supported":
                    flag("requirement_not_supported", f"{r.get('id')} 未获支持：{r.get('reason', '')}")
                if (not isinstance(frames, list) or not frames or
                        any(type(i) is not int or i not in ids for i in frames)):
                    flag("requirement_evidence_invalid", f"{r.get('id')} 缺少有效证据帧。")

    ref_text = json.dumps(reference, ensure_ascii=False)
    if re.search(r"整个机体|全机|机体完全|安全距离|无碰撞|collision.free|body clearance", ref_text, re.I):
        flag("body_clearance_unverified", "只有相机画面与估计轨迹，没有机体外形、障碍几何或碰撞真值，不能确认整个机体安全通过。")
    if original == "uncertain":
        flag("model_uncertain", "模型自身无法判断。")
    audit=record.get('visual_audit')
    if audit is not None:
        if audit.get('execution')!='succeeded':
            flag('visual_audit_unavailable','生成画面检查没有完整执行，不能自动进入候选。')
        elif audit.get('issues'):
            flag('visual_anomaly_suspected','画面检查提出了具体疑点，保留证据并转复核；不等同于已证实违反物理规律。',audit['issues'])
        if audit.get('unknown_checks'):
            flag('visual_audit_inconclusive','部分画面检查证据不足，不能按没有问题放行。',audit['unknown_checks'])
    comparison_frames=comparison.get("evidence_frames", [])
    if (not ids or not isinstance(comparison_frames,list) or not comparison_frames or
            any(type(i) is not int or i not in ids for i in comparison_frames)):
        flag("evidence_invalid", "模型结论缺少有效抽帧来源。")
    effective = original if original in {"consistent", "inconsistent", "uncertain"} else "uncertain"
    if findings and effective == "consistent":
        effective = "uncertain"
    # Contradictory evidence cannot become automatic rejection either.
    if any(f["code"] in {"cross_stage_check_unresolved", "cross_stage_motion_conflict", "object_motion_conflict"} for f in findings):
        effective = "uncertain"
    # An unavailable call must not preserve a stale decision.
    if record.get("execution") != "succeeded":
        effective = "uncertain"
    inputs=dict(observation=observation,comparison=comparison,evidence=record.get('evidence',[]),reference=reference)
    if audit is not None:inputs.update(visual_audit=audit,reference_requirements=record.get('reference_requirements'))
    return dict(version=VERSION if audit is None else 'semantic-conflict-guard-1.1.0', execution="succeeded", original_decision=original,
        effective_decision=effective, status="candidate" if effective == "consistent" else "needs_review",
        candidate_pass=effective == "consistent" and not findings,
        auto_accept=False, training_eligible=False, human_review_status="pending",
        findings=findings, model_called=False,
        input_sha256=digest(inputs),
        scope="text_conflict_and_evidence_guard_not_physical_collision_verification")

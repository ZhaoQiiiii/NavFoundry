"""生成视频的画面检查：独立观察、局部连续帧复查，不输出物理真值。

这里只定义检查合同、抽帧范围和结果校验。模型请求仍通过统一客户端，
原视频不改动；每次看的原帧、原响应、参数和耗时都由标注算子保存。
"""
import json
import re

import numpy as np

VERSION = "generated-video-audit-v1"
CHECKS = {
    "viewpoint": "拍摄视角：第一视角、旁观视角是否混淆或中途切换",
    "object_persistence": "物体是否无来源地出现、消失或复制；区分遮挡、出画和远小近大",
    "shape_stability": "物体结构和材质是否异常变化；区分正常透视、镜头畸变和运动模糊",
    "surface_penetration": "是否有穿过实体表面的可见证据；不要把门洞、窗洞或正常空隙当作穿模",
    "motion_continuity": "相机和物体是否跳变、瞬移或前后运动不连续",
    "contact_landing": "如涉及接触/降落，是否真的出现接近、接触和停稳；不把靠近当落地",
    "clearance": "通行间隙是否明显可疑；没有尺度和机体尺寸时不能保证安全通过",
    "camera_object_motion": "区分拍摄相机运动与画面里另一物体的运动，不把第三人称动作当作相机动作",
}
STATUSES = ["no_visible_issue", "suspected", "not_judgeable", "not_applicable"]
PROMPT = (
    "逐项检查生成视频本身的画面是否合理。输入是按原始时间排序的图片，"
    "只能引用附带的原视频帧号。不要猜原任务，不用‘轨迹能算出来’证明物理正确。"
    "对提供的每个检查ID恰好返回一项，status只能是no_visible_issue（本次画面未见问题）、"
    "suspected（有可见疑点）、not_judgeable（证据不足）、not_applicable（此片段不涉及）。"
    "每项写具体理由和证据帧；suspected至少提供前后两个不同帧。"
    "物体出画、遮挡、透视变大、鱼眼畸变不自动等于异常；无法排除这些解释时如实写不确定。"
    "不要把‘未看到异常’写成‘符合物理规律’。summary写一两句自然中文。只返回指定JSON。"
)


def task_requirements(source):
    """保留中文指令和实际生成 Prompt 的全部视觉描述，标明各自来源。

    不凭任务名补造要求。声音部分不参与视觉检查，原始全文仍在来源清单里。
    中文指令与英文生成要求若互相矛盾，由模型报告，不能覆盖其中一方。
    """
    ref = source.get("instruction") or source.get("reference_caption") or ""
    if not isinstance(ref, str):
        ref = json.dumps(ref, ensure_ascii=False)
    rows = []
    for text in re.split(r"[，,；;。\n]+", ref):
        if text.strip():
            rows.append(dict(id=f"R{len(rows)+1}", text=text.strip(), origin="instruction"))
    prompt = (source.get("generation") or {}).get("prompt", "")
    visual = re.split(r"\n\s*(?:overall_soundscape|non_diegetic_music)\s*:", prompt, flags=re.I)[0]
    visual = re.sub(r"^integrated_multimodal_description\s*:\s*", "", visual, flags=re.I).strip()
    for i, text in enumerate(filter(None, (p.strip() for p in re.split(r"(?<=[.!?。！？])\s+|\n+", visual))), 1):
        rows.append(dict(id=f"G{i}", text=text, origin="generation_prompt"))
    return rows


def schema(indices):
    props = dict(id={"type":"string", "enum":list(CHECKS)},
        status={"type":"string", "enum":STATUSES}, reason={"type":"string"},
        evidence_frames={"type":"array", "items":{"type":"integer", "enum":indices}})
    fields = dict(summary={"type":"string"}, checks={"type":"array", "items":{
        "type":"object", "properties":props, "required":list(props), "additionalProperties":False}})
    return {"type":"object", "properties":fields, "required":list(fields), "additionalProperties":False}


def parse(text, indices):
    text = text.strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    obj = json.loads(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("summary"), str) or not isinstance(obj.get("checks"), list):
        raise ValueError("visual_audit_invalid_structure")
    if (len(obj['checks']) != len(CHECKS) or
            any(not isinstance(c,dict) or not isinstance(c.get('id'),str) for c in obj['checks']) or
            {c['id'] for c in obj['checks']} != set(CHECKS)):
        raise ValueError("visual_audit_incomplete_checks")
    for c in obj['checks']:
        if not isinstance(c.get('reason'),str) or not c['reason'].strip() or c.get('status') not in STATUSES:
            raise ValueError("visual_audit_invalid_check")
        ids = c.get('evidence_frames')
        if not isinstance(ids,list) or any(type(i) is not int or i not in indices for i in ids):
            raise ValueError("visual_audit_invalid_evidence")
        if c['status'] in {'suspected','no_visible_issue'} and not ids:
            raise ValueError("visual_audit_missing_evidence")
        if c['status']=='suspected' and len(set(ids))<2:
            raise ValueError("visual_audit_temporal_evidence_required")
    return obj


def dense_ranges(pts, start, end, coarse, limit=24):
    """每个分析范围补看结尾一秒，以及可疑处（无疑点则中段）一秒。

    短视频优先使用连续原帧；超过24帧时均匀取样并记录未全覆盖。
    不在镜头/时间边界之外取帧。可疑位置过多也不会无限增加请求。
    """
    if not 0 <= start < end <= len(pts) or limit < 2:
        raise ValueError('visual_audit_invalid_range')
    suspects=[c for c in coarse['checks'] if c['status']=='suspected']
    selected = next((sorted(set(c['evidence_frames'])) for c in suspects if c['evidence_frames']), [])
    center = float(np.median([pts[i] for i in selected])) if selected else (pts[start]+pts[end-1])/2
    proposals=[('ending',max(pts[start],pts[end-1]-1),pts[end-1]),
        ('suspected' if selected else 'middle', max(pts[start],center-.5),min(pts[end-1],center+.5))]
    result=[]
    for name,lo,hi in proposals:
        all_ids=[i for i in range(start,end) if lo-1e-6<=pts[i]<=hi+1e-6]
        ids=all_ids if len(all_ids)<=limit else [all_ids[i] for i in np.linspace(0,len(all_ids)-1,limit,dtype=int)]
        if not ids or any(ids==r['indices'] for r in result):continue
        result.append(dict(name=name,indices=ids,source_frames_in_range=len(all_ids),
            full_frame_coverage=len(ids)==len(all_ids),start_pts=pts[ids[0]],end_pts=pts[ids[-1]]))
    return result


def summarize(passes):
    """每轮独立结论保留；局部没看见不能撤销总览提出的疑点。"""
    issues=[];unknown=[]
    for p in passes:
        for c in p['result']['checks']:
            item=dict(c,phase=p['phase'])
            if c['status']=='suspected':issues.append(item)
            elif c['status']=='not_judgeable':unknown.append(item)
    return dict(execution='succeeded',status='needs_review' if issues or unknown else 'no_visible_issue_in_sampled_frames',
        issues=issues,unknown_checks=unknown,passes=passes,version=VERSION,
        physical_validity='not_verified',auto_accept=False,training_eligible=False)


def comparison_summary(audit):
    # Keep the full responses on disk; avoid repeating long checklists into the next request.
    return dict(status=audit['status'],physical_validity='not_verified',
        issues=[dict(id=c['id'],reason=c['reason'],evidence_frames=c['evidence_frames'],phase=c['phase']) for c in audit['issues']],
        unknown_checks=sorted({c['id'] for c in audit['unknown_checks']}),
        note='额外复查的帧不一定在本次图片中；本次evidence_frames仍只能引用本次附图。疑点不可忽略，不能据此证明物理安全。')

"""按画面事实复查，不把“人标有问题”当成物理异常真值。

三路各自只收到视频帧，不收到任务名称、人标、原 Prompt 或其他路的回答。
presence 记录画面实体，motion 记录相对运动，stability 看连续原帧中的抖动。
每个发现另记 physical_status；移动的门/车、首帧已有的无人机不能自动算生成错误。
"""
import base64
import io
import json
import time
from pathlib import Path

from video2data.common.inference import SharedModelClient
from video2data.common.storage.local import atomic_json, digest, sha256

VERSION = "visual-criteria-v1"
LANES = {
    "presence": ("无人机和前景机件", "逐段记录无人机、机身、旋翼、伸入画面的机械部件。区分独立无人机与当前相机所在设备的机身/旋翼。先看原帧0，再跟踪同一物体；从第一帧就有不能叫凭空出现。后面变清晰不等于新生成。没有原任务和参考图，不判断它是否无关、选错或不应该出现。"),
    "motion": ("物体相对运动", "分别描述相机和物体运动。门、车辆、推车也要检查，不能因为它们本来能动就跳过。找地面接缝、门框、墙角等固定参照；区分仅在图像中移动、物体相对环境真实移动和无法区分。门打开/车行驶是可观察运动，不自动算物理错误；桌脚相对地面滑移、固定结构变形、无原因出现消失等要写出前后证据。未见驱动力不能证明没有驱动力；有正常解释也不能抹掉观察到的运动。"),
    "stability": ("视角抖动", "查看提供的连续原帧小段，找背景整体短时往返跳动、滚转抖动或突然不连续。平滑转向、缓慢摇摆和前进不自动算抖动。不同 burst 是不同时间小段，绝对不能把小段之间跳过的时间当画面跳变。结论仅覆盖这些原速小段，范围外写未覆盖；看不清时用 uncertain。")
}
KINDS = {
    "presence": ["independent_drone", "camera_body_or_propeller", "foreground_mechanical_part", "unclear_object"],
    "motion": ["relative_object_motion", "image_motion_only", "structural_change", "appearance_disappearance", "unclear_motion"],
    "stability": ["camera_jitter", "smooth_camera_motion", "unclear_stability"]
}


def prompt(lane):
    title, task = LANES[lane]
    return ("只根据原视频证据做画面检查。忽略指令遵循和首帧是否符合生成要求。不要猜任务，不把人标、模型结论或缺少真实尺度当答案。\n"
            + title + "：" + task + "\n"
            "输出 JSON。observation 是看见的事实；normal_explanation 写正常解释及其可见依据，不能编造画外人物或动力。"
            "physical_status 只能是 anomaly / no_visible_anomaly / uncertain / not_applicable。"
            "anomaly 必须有明确前后画面证据；没有看到异常不等于物理正确。"
            "summary 用完整的一段中文讲清楚看到了什么。每个本路相关实体或现象在 findings 单独列出；没有则 findings=[]。"
            "不要额外输出 metric_status，程序按 findings 中的事实类型统计，不让状态和描述互相打架。"
            "summary 和 evidence_frames 必须有内容。每个发现的 start_frame 和 end_frame 必须出现在它的 evidence_frames 中，且前者不大于后者。"
            "first_frame_present=yes 时必须把原帧0列为证据。camera_jitter 必须引用同一个 burst 内至少3张原帧号连续的帧。")


def schema(lane, indices):
    frame = {"type": "integer", "enum": indices}
    props = {
        "kind": {"type": "string", "enum": KINDS[lane]},
        "subject": {"type": "string"},
        "first_frame_present": {"type": "string", "enum": ["yes", "no", "uncertain"]},
        "start_frame": frame, "end_frame": frame,
        "evidence_frames": {"type": "array", "items": frame, "minItems": 2},
        "observation": {"type": "string"}, "reference": {"type": "string"},
        "normal_explanation": {"type": "string"},
        "physical_status": {"type": "string", "enum": ["anomaly", "no_visible_anomaly", "uncertain", "not_applicable"]}
    }
    fields = {
        "lane": {"type": "string", "enum": [lane]},
        "summary": {"type": "string"},
        "evidence_frames": {"type": "array", "items": frame, "minItems": 2},
        "findings": {"type": "array", "items": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}}
    }
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def parse(text, lane, evidence):
    import jsonschema
    text = text.strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    obj = json.loads(text)
    indices = [e["frame"] for e in evidence]
    jsonschema.validate(obj, schema(lane, indices))
    if not obj["summary"].strip() or len(set(obj["evidence_frames"])) < 2:
        raise ValueError("missing_visual_evidence")
    for row in obj["findings"]:
        if len(set(row["evidence_frames"])) < 2 or row["start_frame"] > row["end_frame"]:
            raise ValueError("invalid_finding_interval")
        if not all(row[k].strip() for k in ("subject", "observation", "reference", "normal_explanation")):
            raise ValueError("missing_finding_description")
        if not {row["start_frame"], row["end_frame"]}.issubset(row["evidence_frames"]):
            raise ValueError("interval_without_evidence")
        if row["first_frame_present"] == "yes" and 0 not in row["evidence_frames"]:
            raise ValueError("first_frame_claim_without_frame_zero")
        if lane == "stability" and row["kind"] == "camera_jitter":
            # 连续帧必须来自同一个 burst；小段之间的时间跳过不能作为抖动证据。
            selected = [e for e in evidence if e["frame"] in row["evidence_frames"]]
            valid = any(a["burst"] == b["burst"] == c["burst"] and a["frame"]+1 == b["frame"] and b["frame"]+1 == c["frame"]
                        for a, b, c in zip(selected, selected[1:], selected[2:]))
            if not valid:
                raise ValueError("jitter_requires_consecutive_source_frames")
    kinds = {r["kind"] for r in obj["findings"]}
    positive = {"independent_drone", "camera_body_or_propeller", "foreground_mechanical_part", "relative_object_motion", "structural_change", "appearance_disappearance", "camera_jitter"}
    obj["metric_status"] = "observed" if kinds & positive else "uncertain" if any(k.startswith("unclear_") for k in kinds) else "not_observed"
    return obj


def image_url(path, size):
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB"); im.thumbnail((size, size))
        buffer = io.BytesIO(); im.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def contact_sheet(evidence, folder, settings):
    """单图入口的显式适配：不丢帧、不裁对象，保留时序与原图映射。

    拼图会改变每帧的有效分辨率，因此只能作为独立输入实验，不能叫模型单变量对照。
    不修改服务端限制，不在请求里传入提高限额的参数。
    """
    import math
    from PIL import Image, ImageDraw, ImageFont
    if not evidence or len({e['frame'] for e in evidence}) != len(evidence):
        raise ValueError('invalid_contact_sheet_frames')
    if any(a['frame'] >= b['frame'] or a['pts'] >= b['pts'] for a,b in zip(evidence,evidence[1:])):
        raise ValueError('contact_sheet_not_chronological')
    columns = int(settings.get('contact_sheet_columns', 6))
    width = int(settings.get('contact_sheet_tile_width', 416))
    height = int(settings.get('contact_sheet_tile_height', 240))
    if not 1 <= columns <= 8 or not 128 <= width <= 1024 or not 128 <= height <= 1024:
        raise ValueError('invalid_contact_sheet_layout')
    label_height = 28
    board = Image.new('RGB',(columns*width, math.ceil(len(evidence)/columns)*(height+label_height)),(18,22,28))
    draw = ImageDraw.Draw(board); font = ImageFont.load_default(size=18); tiles=[]
    for n,e in enumerate(evidence):
        if sha256(e['path']) != e['sha256']:
            raise ValueError('evidence_changed')
        x=(n%columns)*width; y=(n//columns)*(height+label_height)
        with Image.open(e['path']) as im:
            original_size=list(im.size); im=im.convert('RGB'); im.thumbnail((width,height))
            xx=x+(width-im.width)//2; yy=y+(height-im.height)//2
            board.paste(im,(xx,yy))
            bounds=[xx,yy,xx+im.width,yy+im.height]
        draw.text((x+5,y+height+3),f"F{e['frame']}  {e['pts']:.3f}s  {e.get('burst','overview')}",font=font,fill='white')
        tiles.append(dict(frame=e['frame'],pts=e['pts'],burst=e.get('burst','overview'),
                          source_sha256=e['sha256'],original_size=original_size,image_box=bounds))
    path=Path(folder)/'contact_sheet.jpg'; board.save(path,quality=95)
    meta=dict(format='contact_sheet_v1',path=str(path),sha256=sha256(path),size=list(board.size),
              columns=columns,tiles=tiles,frame_sampling_changed=False,server_resize='unknown',
              limitation='单张时序拼图；每帧缩小；服务端是否进一步缩放未知；不是原多图输入的单变量模型对照')
    atomic_json(Path(folder)/'contact_sheet.json',meta)
    return meta


def inspect(evidence, lane, folder, model, settings, protocol=None):
    """一次请求一个指标；原回复先保存，再解析。失败不变成正常。"""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
    # 请求保存、模型适配和失败处理共用；新分类只替换提示、Schema、解析器。
    import sys
    protocol = protocol or sys.modules[__name__]
    indices = [e["frame"] for e in evidence]
    output_schema = protocol.schema(lane, indices)
    system = protocol.prompt(lane)
    content = [{"type": "text", "text": "以下是按原始时间顺序排列的视频帧。输出结构：" + json.dumps(output_schema, ensure_ascii=False)}]
    evidence_format=settings.get('evidence_format','multi_image')
    transport=None
    if evidence_format=='contact_sheet':
        transport=contact_sheet(evidence,folder,settings)
        content.extend([{'type':'text','text':'下图按从左到右、从上到下排列。每格 F 是原帧号，s 是原始秒数；不同 burst 之间有未展示的时间，不能当成连续画面。'+
                        json.dumps([dict(frame=e['frame'],pts=e['pts'],burst=e.get('burst','overview')) for e in evidence],ensure_ascii=False)},
                        {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(Path(transport['path']).read_bytes()).decode()}}])
    elif evidence_format=='multi_image':
        for e in evidence:
            if sha256(e["path"]) != e["sha256"]:
                raise ValueError("evidence_changed")
            content.extend([{"type": "text", "text": f"原帧 {e['frame']}，PTS {e['pts']:.6f} 秒，连续小段 {e.get('burst', 'overview')}"},
                            {"type": "image_url", "image_url": {"url": image_url(e["path"], settings["max_image_side"])}}])
    else:
        raise ValueError('unsupported_evidence_format')
    payload = dict(model=model["model"], messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
                   temperature=0, max_tokens=settings["max_tokens"], reasoning_effort=model.get("reasoning_effort", "none"),
                   response_format={"type": "json_schema", "json_schema": {"name": "visual_"+lane, "strict": True, "schema": output_schema}})
    if model["model"].startswith("Qwen"):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    atomic_json(folder/"request.json", dict(version=protocol.VERSION, lane=lane, prompt=system, evidence=evidence, model=model,
                output_schema=output_schema, settings=settings, payload_sha256=digest(payload), human_labels_in_request=False,
                evidence_format=evidence_format,transport=transport))
    client = SharedModelClient({**model, "concurrency": 1, "max_retries": 0})
    result = dict(execution="failed", judgment=None, human_review="unreviewed", training_eligible=False)
    started = time.monotonic()
    try:
        response = client.post(payload, {"operator": protocol.VERSION, "lane": lane})
        atomic_json(folder/"response.json", response)
        if response["choices"][0].get("finish_reason") == "length":
            raise ValueError("model_output_truncated")
        result.update(execution="succeeded", judgment=protocol.parse(response["choices"][0]["message"]["content"], lane, evidence))
    except Exception as exc:
        # 不保存可能携带请求体或凭据的异常文本。
        safe = str(exc)
        result["error"] = safe if safe.replace("_", "").isalnum() and len(safe) < 90 else type(exc).__name__
    result["seconds"] = time.monotonic()-started
    atomic_json(folder/"receipts.json", client.receipts)
    atomic_json(folder/"result.json", result)
    return result

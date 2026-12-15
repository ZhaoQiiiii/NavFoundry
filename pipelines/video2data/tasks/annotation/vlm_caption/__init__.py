"""完整 Caption、可选生成画面检查与指令比对，分别保存证据。

第一步只给抽帧证据，不给原指令，让模型直接写完整单段 Caption。
启用 visual_audit 后补充全段抽帧检查、结尾及疑点附近的加密检查。
最后结合完整指令、生成要求和有效轨迹摘要比较；无参考指令则保持无法判断。
输入帧号、Prompt、原始响应、模型信息与耗时均留档。模型服务由配置选择，
本批使用共享 DeepSeek1017；阶段键为 caption，模型配置仍是 models.qwen。
"""
import json


import time


from urllib.parse import urlsplit

import cv2


from video2data.common.storage.local import atomic_json
from video2data.common.utils.timing import timed, span


from video2data.common.io.video import sample_indices

from video2data.deploy.models import gpu_runtime

from video2data.tasks.annotation.task_annotate.semantic_gate import assess, requirements


from video2data.tasks.alignment.camera_pose_estimate.shared import *
from . import visual_audit

CAPTION_VERSION = "video-observation-paragraph-v1"
OBSERVE = "你在审核一段视频的抽帧。只描述可见证据，不猜任务，不推断真实距离、速度或控制量。只返回JSON。caption必须是一整段自然连贯的中文描述：交代环境与主要对象，按先后顺序写出可见的镜头运动、对象变化及结束时画面；通常3至6句话，不写标题、项目符号、字段名或换行，不机械罗列物体。画面没有变化就如实写，不编造动作凑字数；移动方向不确定就不指定方向；未看到完整绕行、穿越或碰撞过程时不要断言完成或安全通过。不能从抽帧保证未观察时刻没有异常。short_caption仅供列表标题；scene,completion是简短中文字符串；objects,visible_actions(按时序),anomalies是字符串数组，必须与caption一致。evidence_frames是支持描述的原视频帧号整数数组，不是图片序号。看不清的细节写未知。不要输出推理过程。"
COMPARE = "将视频证据与参考指令比较。参考文本仅是意图，不能改写先前的独立观察来迎合指令。observation_consistency只检查独立观察与本次最终decision是否逻辑一致。例如观察说没有着陆、decision说不符，应是supported；不要因为画面与指令相反就写conflict。指令/Prompt的主语是相机时，必须检查拍摄相机的运动，不能用画面里另一架无人机的位置或动作替代；只见另一架无人机也不足以单独确定拍摄者身份，看不清就not_observable。再逐项核对requirements中的每个ID，返回checks.observation_consistency(supported/conflict/uncertain)和checks.requirements，每项包含id,status(supported/contradicted/not_observable),reason,evidence_frames。描述穿过实体却结论绕行、物体移动却解释为相机绕行、关键经过过程不可见，均不能consistent。若独立描述疑似用词错误，也必须标conflict或uncertain，交人工复核，不能自行忽略。只有每项均有可见证据且无冲突才consistent；任何要求看不到必须uncertain；有明确相反证据才inconsistent。估计相机轨迹不能证明整个机体安全通过或未碰撞。只返回JSON：decision,reason,evidence_frames,checks。"


def local_endpoint(url):
    p = urlsplit(url)
    if p.scheme != "http" or p.hostname not in {"127.0.0.1", "localhost", "::1"} or p.username or p.password or p.query or p.fragment:
        raise ValueError("only_loopback_local_qwen_allowed")
    return url


@timed('annotation.parse_validate_json')
def parse_annotation(text, evidence, comparison=False, require_caption=False):
    """检查模型返回的是合法结构，并只允许引用本次实际给模型看的源帧。
    新推理必须有完整单段 caption；历史冻结结果可按旧合同读取。
    结构合法不等于语义正确，后面还要过冲突检查和人工复核。
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = "\n".join(stripped.splitlines()[1:-1])
    value = json.loads(stripped)
    if not isinstance(value, dict) or not isinstance(value.get("evidence_frames"), list):
        raise ValueError("annotation_schema_invalid")
    if any(type(i) is not int or i not in evidence for i in value["evidence_frames"]):
        raise ValueError("annotation_evidence_out_of_range")
    required = ("decision", "reason") if comparison else ("short_caption", "scene", "objects", "visible_actions", "completion", "anomalies")
    if any(k not in value for k in required):
        raise ValueError("annotation_fields_missing")
    strings = ("reason",) if comparison else ("short_caption", "scene", "completion")
    arrays = () if comparison else ("objects", "visible_actions", "anomalies")
    if any(not isinstance(value[k], str) for k in strings) or any(not isinstance(value[k], list) or any(not isinstance(v, str) for v in value[k]) for k in arrays):
        raise ValueError("annotation_field_type_invalid")
    if not comparison and require_caption:
        caption=value.get('caption')
        if not isinstance(caption,str) or not 20 <= len(caption.strip()) <= 2000:
            raise ValueError('annotation_full_caption_missing_or_invalid')
        if '\n' in caption or '\r' in caption or caption.lstrip().startswith(('#','- ','* ','1.')):
            raise ValueError('annotation_caption_must_be_one_paragraph')
        if not value['evidence_frames']:
            raise ValueError('annotation_caption_evidence_required')
    if comparison and value["decision"] not in {"consistent", "inconsistent", "uncertain"}:
        raise ValueError("annotation_decision_invalid")
    if comparison and value["decision"] != "uncertain" and not value["evidence_frames"]:
        raise ValueError("annotation_evidence_required")
    if comparison and "checks" in value:
        checks=value["checks"]
        if not isinstance(checks,dict) or checks.get("observation_consistency") not in {"supported","conflict","uncertain"} or not isinstance(checks.get("requirements"),list):
            raise ValueError("annotation_checks_invalid")
        for check in checks["requirements"]:
            if not isinstance(check,dict) or not isinstance(check.get("id"),str) or not isinstance(check.get("reason"),str) or check.get("status") not in {"supported","contradicted","not_observable"} or not isinstance(check.get("evidence_frames"),list):
                raise ValueError("annotation_requirement_invalid")
            if any(type(i) is not int or i not in evidence for i in check["evidence_frames"]):
                raise ValueError("annotation_evidence_out_of_range")
    return value


def annotation_schema(indices, comparison=False):
    evidence={"type":"array","items":{"type":"integer","enum":indices}}
    string={"type":"string"};strings={"type":"array","items":string}
    props=({"decision":{"type":"string","enum":["consistent","inconsistent","uncertain"]},"reason":string}
           if comparison else {"caption":{"type":"string","minLength":20,"maxLength":2000},"short_caption":string,"scene":string,"objects":strings,"visible_actions":strings,"completion":string,"anomalies":strings})
    props["evidence_frames"]=evidence
    if comparison:
        check_props={"id":string,"status":{"type":"string","enum":["supported","contradicted","not_observable"]},"reason":string,"evidence_frames":evidence}
        props["checks"]={"type":"object","properties":{
            "observation_consistency":{"type":"string","enum":["supported","conflict","uncertain"]},
            "requirements":{"type":"array","items":{"type":"object","properties":check_props,"required":list(check_props),"additionalProperties":False}}},
            "required":["observation_consistency","requirements"],"additionalProperties":False}
    return {"type":"object","properties":props,"required":list(props),"additionalProperties":False}


@timed('annotation.two_stage')
def annotate(source, qc, segments, folder, config, pose_info=None):
    """每个分析范围先独立描述，再按需对照参考指令。
    按 PTS 确定性抽帧并保留首尾，数量/分辨率由配置限定；模型没看到的帧不作保证。
    逐次保存请求、原响应、解析结果和耗时；第二步失败也保留第一步观察。
    """
    if not qc.get("readable"):
        return dict(execution="blocked", reason="video_not_readable", model_called=False)
    if not config["gpu_enabled"] and config["qwen"].get("mode") != "shared":
        return dict(execution="blocked", reason="gpu_deferred_by_user", model_called=False, results=[])
    if not units(segments):
        return dict(execution="blocked", reason="no_analysis_windows", model_called=False, results=[])
    model = config["qwen"]
    audit_enabled = bool(model.get('visual_audit', {}).get('enabled', False))
    physical_enabled = bool(model.get('physical_screening', {}).get('enabled', False))
    sample_rate = model.get('sample_fps',2)
    frame_limit = model.get('max_frames',24)
    if type(frame_limit) is not int or not 2 <= frame_limit <= 24 or not 0 < sample_rate <= 8:
        raise ValueError('invalid_model_evidence_sampling')
    output_limit = model.get("max_output_tokens", 4096)
    retry_limit = model.get("truncation_retry_tokens", 8192)
    if type(output_limit) is not int or type(retry_limit) is not int or not 256 <= output_limit <= retry_limit <= 8192:
        raise ValueError("qwen_output_token_limits_invalid")
    shared = model.get("mode") == "shared"
    gateway = None
    if shared:
        from video2data.common.inference import SharedModelClient
        gateway = SharedModelClient(model)
    else:
        local_endpoint(model["endpoint"])
        if model["model"] != "Qwen/Qwen3.5-9B" or not model.get("revision") or not model.get("weights_manifest"):
            raise ValueError("qwen_pinned_revision_and_weights_required")
        gpu_runtime.verify_weights(model["weights_manifest"])
    from .vlm_client import VLMClient, img_to_data_url
    class RecordedClient(VLMClient):
        @timed('annotation.image_encode_payload')
        def _build_user_content(self,user_text,frame_paths):
            content=[{"type":"text","text":user_text}]
            for frame,evidence in zip(frame_paths,self.evidence):
                content.append({"type":"text","text":f"原视频帧号 {evidence['source_frame_index']}，PTS {evidence['pts']} 秒。引用此图片必须用这个原视频帧号。"})
                content.append({"type":"image_url","image_url":{"url":img_to_data_url(frame,self.max_image_side,self.jpeg_quality)}})
            return content
        def _post(self, payload):
            if shared and model.get('reasoning_effort'):
                payload['reasoning_effort'] = model['reasoning_effort']
            if not shared or model.get("supports_chat_template_kwargs"):
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["response_format"] = {"type":"json_schema","json_schema":{"name":"video_evidence","strict":True,
                "schema":self.audit_schema or annotation_schema([e["source_frame_index"] for e in self.evidence],self.comparison)}}
            # Retry only an explicitly truncated completed response, once, with
            # identical evidence. Both actual requests remain in the record.
            for limit in dict.fromkeys((payload["max_tokens"], retry_limit)):
                payload["max_tokens"] = limit
                started = time.monotonic()
                with span('annotation.'+self.request_context['phase']+'_request', window_id=self.request_context['analysis_window_id']):
                    response = gateway.post(payload, self.request_context) if shared else super()._post(payload)
                finish = response["choices"][0].get("finish_reason")
                self.calls.append(dict(response=response, seconds=time.monotonic()-started,
                    phase=self.request_context["phase"], max_output_tokens=limit, finish_reason=finish,
                    **({"service_receipt":gateway.receipts[-1]} if shared else {})))
                if finish != "length":
                    return response
            return response
    client = RecordedClient(model["endpoint"], model["model"], concurrency=1, max_retries=1 if shared else 2,
                       timeout=model.get("timeout_seconds", 240), temperature=0, max_tokens=output_limit,
                       max_image_side=model.get('max_image_side',512))
    client.audit_schema = None
    client.calls = []
    client._session().trust_env = False
    output = []
    for seg in units(segments):
        out = folder / unit_id(seg)
        out.mkdir(parents=True, exist_ok=True)
        cache=segment_cache(folder,source,seg,{**model,'caption_version':CAPTION_VERSION,
            'audit_version':visual_audit.VERSION if audit_enabled else None,
            'physical_version':'generated-physical-screen-v1' if physical_enabled else None,
            'prompt_sha256':digest([OBSERVE,COMPARE,visual_audit.PROMPT if audit_enabled else None])},"caption")
        saved=restore_part(cache,out)
        if saved is not None:
            output.append(saved);continue
        with span('annotation.evidence_extract', window_id=unit_id(seg)):
            indices = [seg["start_frame"]+i for i in sample_indices(qc["pts"][seg["start_frame"]:seg["end_frame_exclusive"]],rate=sample_rate,limit=frame_limit)]
            frames = []
            cap = cv2.VideoCapture(source["path"])
            try:
                for i in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError("annotation_frame_decode_failed")
                    path = out / f"frame_{i:06d}.jpg"
                    cv2.imwrite(str(path), frame)
                    frames.append(path)
            finally:
                cap.release()
        evidence = [{"source_frame_index": i, "pts": qc["pts"][i]} for i in indices]
        client.evidence=evidence;client.comparison=False;client.audit_schema=None
        client.request_context = {"sample_id":source["sample_id"], "analysis_window_id":unit_id(seg),
                                  "source_sha256":source["sha256"], "phase":"observation"}
        record = dict(**unit_reference(seg), evidence=evidence, model=model, caption_version=CAPTION_VERSION,
                      start_frame=seg["start_frame"], end_frame_exclusive=seg["end_frame_exclusive"],
                      model_called=True, execution="running", review_status="pending")
        if audit_enabled:
            record['reference_requirements'] = visual_audit.task_requirements(source)
            record['visual_audit'] = dict(execution='running',version=visual_audit.VERSION,
                physical_validity='not_verified',training_eligible=False)
        atomic_json(out / "request.json", dict(observe_prompt=OBSERVE, compare_prompt=COMPARE,
            evidence=evidence, reference=source.get("instruction") or source.get("reference_caption"), model=model,
            inference=dict(temperature=0,max_tokens=output_limit,truncation_retry_tokens=retry_limit,max_image_side=model.get('max_image_side',512),jpeg_quality=90,enable_thinking=False,
                sample_fps_target=sample_rate,max_frames=frame_limit,actual_evidence_frames=len(indices),sampling_scope='deterministic_capped_coverage_including_first_last'),
            visual_audit_prompt=visual_audit.PROMPT if audit_enabled else None,
            reference_requirements=record.get('reference_requirements'),
            observe_schema=annotation_schema(indices),compare_schema=annotation_schema(indices,True)))
        began = time.monotonic()
        try:
            raw = client.call_vlm(OBSERVE, json.dumps(evidence), frame_paths=frames, parse=lambda t:t)
            atomic_json(out / "observation_response.json", {"raw": raw})
            if client.calls[-1].get("finish_reason") == "length":
                raise ValueError("qwen_output_truncated_at_limit")
            observation = parse_annotation(raw, indices, require_caption=True)
            # Keep independently observed text even if reference comparison fails.
            record['observation'] = observation
            if physical_enabled:
                from .physical_screening import screen
                # 单独输出生成画面判断，不把原指令不符混进异常清单。
                record['physical_screening']=screen(source,qc['pts'],seg['start_frame'],seg['end_frame_exclusive'],out/'physical_screening',model)
            if audit_enabled:
                # The independent caption is frozen before the targeted checks see any task intent.
                passes=[]
                def check_visual(phase, selected, selected_frames, sampling):
                    client.comparison=False
                    client.evidence=[dict(source_frame_index=i,pts=qc['pts'][i]) for i in selected]
                    client.audit_schema=visual_audit.schema(selected)
                    client.request_context['phase']=phase
                    payload=dict(checks=visual_audit.CHECKS,evidence=client.evidence,
                        scope='local_continuous_range' if phase!='visual_overview' else 'whole_window_sampled',
                        sampling=sampling)
                    atomic_json(out/(phase+'_request.json'),dict(prompt=visual_audit.PROMPT,input=payload,
                        model=model['model'],schema=client.audit_schema))
                    t=time.monotonic()
                    raw=client.call_vlm(visual_audit.PROMPT,json.dumps(payload,ensure_ascii=False),frame_paths=selected_frames,parse=lambda x:x)
                    atomic_json(out/(phase+'_response.json'),dict(raw=raw))
                    if client.calls[-1].get('finish_reason')=='length':raise ValueError('visual_audit_output_truncated')
                    result=visual_audit.parse(raw,selected)
                    p=dict(phase=phase,result=result,evidence=client.evidence,sampling=sampling,
                        images=[str(x.relative_to(out)) for x in selected_frames],seconds=time.monotonic()-t)
                    atomic_json(out/(phase+'_result.json'),p);passes.append(p)
                    return result
                coarse=check_visual('visual_overview',indices,frames,dict(full_frame_coverage=len(indices)==seg['end_frame_exclusive']-seg['start_frame']))
                for region in visual_audit.dense_ranges(qc['pts'],seg['start_frame'],seg['end_frame_exclusive'],coarse,frame_limit):
                    phase='visual_'+region['name'];dense_frames=[]
                    cap=cv2.VideoCapture(source['path'])
                    try:
                        with span('annotation.dense_evidence_extract',window_id=unit_id(seg)):
                            for i in region['indices']:
                                cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,frame=cap.read()
                                if not ok:raise ValueError('visual_audit_frame_decode_failed')
                                path=out/f'frame_{i:06d}.jpg';cv2.imwrite(str(path),frame);dense_frames.append(path)
                    finally:cap.release()
                    check_visual(phase,region['indices'],dense_frames,region)
                record['visual_audit']=visual_audit.summarize(passes)
                atomic_json(out/'visual_audit.json',record['visual_audit'])
                client.audit_schema=None;client.evidence=evidence
            reference = source.get("instruction") or source.get("reference_caption")
            if reference and model.get('comparison_enabled', True):
                pose_rows = (pose_info or {}).get("rows", [])
                if not pose_rows:
                    pose_rows = next((s.get("rows", []) for s in (pose_info or {}).get("shots", []) if unit_id(s) == unit_id(seg)), [])
                valid = [p for p in pose_rows if seg["start_frame"] <= p["source_frame_index"] < seg["end_frame_exclusive"]]
                summary = dict(valid_count=len(valid), coordinate="window_local_camera_estimate", metric_ground_truth=False,
                               sampled_positions=[{"frame":p["source_frame_index"], "position":p["position"]} for p in valid[::max(1,len(valid)//6)]])
                comparison_input = dict(reference=reference, requirements=record.get('reference_requirements') or requirements(reference), observation=observation, evidence=evidence, trajectory_summary=summary)
                if audit_enabled:
                    comparison_input['generation_prompt']=(source.get('generation') or {}).get('prompt')
                    comparison_input['visual_audit']=visual_audit.comparison_summary(record['visual_audit'])
                    comparison_input['instruction_scope']='逐项核对中文指令和实际生成Prompt里的视觉要求。第一视角、终点停稳也要检查；相互矛盾或无法看到的要求不能算通过。'
                atomic_json(out / "comparison_input.json", comparison_input)
                client.comparison=True
                client.request_context["phase"] = "comparison"
                raw = client.call_vlm(COMPARE, json.dumps(comparison_input, ensure_ascii=False), frame_paths=frames, parse=lambda t:t)
                atomic_json(out / "comparison_response.json", {"raw": raw})
                if client.calls[-1].get("finish_reason") == "length":
                    raise ValueError("qwen_output_truncated_at_limit")
                comparison = parse_annotation(raw, indices, True)
            else:
                comparison = dict(decision="uncertain", reason="task_comparison_disabled" if not model.get('comparison_enabled',True) else "no_reference_annotation", evidence_frames=[])
            record.update(execution="succeeded", observation=observation, comparison=comparison)
            with span('annotation.semantic_conflict_check'):
                record["screening"] = assess(record, reference)
        except (ValueError, RuntimeError, json.JSONDecodeError) as error:
            import re
            reason=str(error) if re.fullmatch(r'[a-z0-9_]{1,96}',str(error)) else type(error).__name__
            record.update(execution="failed", reason=reason, status="needs_review")
            if audit_enabled and record['visual_audit'].get('execution')=='running':
                record['visual_audit'].update(execution='failed',reason=reason)
        record["seconds"] = time.monotonic()-began
        record["response_count"] = len(client.calls)
        with span('annotation.responses_checkpoint_write'):
            atomic_json(out / "responses.json", client.calls)
            if shared:
                atomic_json(out / "service_receipts.json", gateway.receipts)
                gateway.receipts = []
            client.calls = []
            atomic_json(out / "result.json", record)
            save_part(cache,out,record)
        output.append(record)
    return dict(execution="succeeded" if output and all(r["execution"]=="succeeded" for r in output) else "failed", model_called=bool(output), results=output, review_status="pending",
                scope="sampled_frame_evidence_not_full_video_or_human_acceptance")


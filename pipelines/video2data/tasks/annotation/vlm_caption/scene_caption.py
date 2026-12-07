"""普通场景成片的独立观察 Caption。生成 Prompt 不进入本次观察请求。"""
import base64
import time
from pathlib import Path
import cv2
from video2data.common.storage.local import atomic_json, read_json, digest, sha256
from . import OBSERVE, annotation_schema, parse_annotation

GAME_ART_OBSERVE = (
    '你在记录一段游戏美术展示视频。只根据给出的原帧描述实际画面，不知道生成要求。'
    '只返回符合所给结构的JSON。caption是一整段自然中文，交代画面风格、主要物体的外形与颜色、'
    '环境、光照，以及先后可见的动作和画面变化。通常3至5句话，不写标题或列表。'
    '静止就如实写静止，不编造飞行、导航、任务完成或安全结论。'
    '对象身份不确定时描述可见外形。不能从几帧保证整段没有异常。'
    'short_caption是简短中文标题；scene描述环境；objects、visible_actions、anomalies为字符串数组。'
    'completion只写“本次为画面展示，无任务完成判定”。'
    'anomalies仅记录这些帧实际可见的结构或时序问题，没有就为空数组。'
    'evidence_frames使用原视频帧号，不使用图片顺序号。不要输出推理过程。'
)


def caption_video(path, folder, client, purpose='ordinary_scene', samples=5):
    path, folder = Path(path), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    source_hash = sha256(path)
    observer = GAME_ART_OBSERVE if purpose == 'game_art' else OBSERVE
    output = folder / 'caption.json'
    cached = None
    if output.exists():
        result = read_json(output)
        if result['source_sha256'] != source_hash or result['model'] != client.config['model']:
            raise ValueError('caption_source_or_model_changed')
        if read_json(folder/'request.json').get('system_prompt') != observer:
            raise ValueError('caption_prompt_changed_use_new_version')
        cached = result
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    if count < 2 or fps <= 0:
        cap.release(); raise ValueError('caption_video_unreadable')
    if type(samples) is not int or not 2<=samples<=49:raise ValueError('invalid_caption_samples')
    indices = sorted({round((count-1)*i/(samples-1)) for i in range(samples)})
    label = '游戏美术展示' if purpose == 'game_art' else '普通场景'
    content = [{'type':'text','text':f'只根据这些{label}成片原帧写一整段自然中文Caption；不要猜测生成要求。'}]
    evidence = []
    try:
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, frame = cap.read()
            if not ok: raise ValueError('caption_evidence_decode_failed')
            h,w = frame.shape[:2]; frame = cv2.resize(frame, (640,round(h*640/w)))
            _, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY,85])
            evidence.append({'frame':i,'pts':i/fps})
            content.extend([{'type':'text','text':f'原视频帧号{i}，PTS{i/fps:.3f}秒。'},
                {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(encoded).decode()}}])
    finally: cap.release()
    payload = {'model':client.config['model'],'messages':[{'role':'system','content':observer},
        {'role':'user','content':content}],'temperature':0,'max_tokens':1800,
        'response_format':{'type':'json_schema','json_schema':{'name':'scene_caption','strict':True,
            'schema':annotation_schema(indices)}}}
    if purpose == 'background_studio':
        payload['chat_template_kwargs']={'enable_thinking':False}
        payload['reasoning_effort']='none'
    if cached is not None:
        if read_json(folder/'request.json')['payload_sha256'] != digest(payload):
            raise ValueError('caption_evidence_or_schema_changed_use_new_version')
        return cached
    atomic_json(folder/'request.json', {'model':client.config['model'],'system_prompt':observer,
        'source_sha256':source_hash,'evidence':evidence,'payload_sha256':digest(payload)})
    started = time.monotonic()
    raw = client.post(payload, context={'stage':purpose+'_caption','source_sha256':source_hash})
    atomic_json(folder/'raw_response.json', raw)
    if raw['choices'][0].get('finish_reason')=='length':raise ValueError('caption_response_truncated')
    result = parse_annotation(raw['choices'][0]['message']['content'], indices, require_caption=True)
    result.update(model=raw['model'],seconds=time.monotonic()-started,source_sha256=source_hash,
                  evidence=evidence,role='model_observation_not_human_acceptance')
    atomic_json(output,result)
    return result

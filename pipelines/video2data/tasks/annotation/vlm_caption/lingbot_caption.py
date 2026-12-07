"""同事的单段 Caption 风格适配：看完整时间范围，不假定 33 帧等于 5 秒。

这里只生成描述，不决定视频合格与否。模型还是本批已授权的 DeepSeek，
不把更换模板称为部署 Lingbot 或复现同事的 Qwen 效果。
"""
import json
import re
import time
from pathlib import Path
from video2data.common.inference import SharedModelClient
from video2data.common.storage.local import atomic_json, digest
from .badcase_specialists import encoded_frame

VERSION = 'lingbot-style-source-pts-v1'
REFERENCE = Path(__file__).with_name('prompts')/'lingbot_colleague_reference.txt'


def prompt():
    text = REFERENCE.read_text().strip()
    start = text.index('- Eleven sampled frames')
    end = text.index('## CORE EVIDENCE POLICY')
    text = text[:start] + ('- A chronological sequence of sampled frames, each labeled with its actual '
        'SOURCE PTS in seconds and original source-frame index.\n'
        'The first and last source frames are included. Samples span the entire stated video. '
        'They are sparse observations, not a guarantee of every intermediate event.\n\n') + text[end:]
    text = text.replace('The final sampled frame is labeled with the full VIDEO DURATION. Use this endpoint when the\n'
                        '  visible action or camera motion continues through the final frame.',
                        'The last frame is labeled with its actual SOURCE PTS. Use the supplied label, '
                        'never stretch the timestamps to a fixed five-second duration.')
    text = text.replace('Never claim that an object appears or disappears unless the sequence supports it entering,\n'
                        '  leaving, becoming occluded, or being revealed.',
                        'If a clearly visible surface changes from empty to occupied, describe that visible change. '
                        'Do not invent entry, exit, occlusion, or camera motion to explain it. '
                        'Do not diagnose a physical violation in the caption; a separate check handles that.')
    return text + ('\nDo not conclude that the whole video is physically valid, anomaly-free, or safe. '
                   'A caption is a description, not a quality approval. Use only the actual supplied timestamps.\n')


def parse_caption(text, last_pts):
    """格式与时间范围校验；通过仅表示能使用该描述，不表示内容正确。"""
    text = text.strip()
    if '</think>' in text:
        text = text.rsplit('</think>', 1)[1].strip()
    if not 40 <= len(text) < 1000 or '\n' in text or text.startswith(('#', '- ', '```')):
        raise ValueError('caption_not_single_bounded_paragraph')
    stamps = [float(x) for x in re.findall(r'(?<![\w.])(\d+(?:\.\d+)?)\s*(?:s\b|seconds?\b)', text)]
    if not stamps:
        raise ValueError('caption_missing_time_reference')
    if any(t > last_pts + .051 for t in stamps):
        raise ValueError('caption_timestamp_outside_source')
    return {'caption': text, 'mentioned_times': stamps}


def annotate(row, evidence, model, folder, settings):
    """一次独立请求；原回复先落盘，失败保留原因，绝不拿原 Prompt 冒充新标注。"""
    folder = Path(folder);folder.mkdir(parents=True, exist_ok=False)
    reference = row['source'].get('generation', {}).get('prompt') or row['source'].get('instruction') or ''
    last_pts = row['pts'][-1]
    text = f'ORIGINAL PROMPT (intention, not proof):\n{reference}\n\nVIDEO DURATION / last visible SOURCE PTS: {last_pts:.6f} seconds.\n'
    content = [{'type':'text', 'text':text}]
    for e in evidence:
        content.extend([{'type':'text','text':f"Source frame {e['frame']}, actual SOURCE PTS {e['pts']:.6f}s."},
                        {'type':'image_url','image_url':{'url':encoded_frame(e['path'],e['sha256'],settings['max_image_side'])}}])
    payload = dict(model=model['model'],messages=[{'role':'system','content':prompt()},{'role':'user','content':content}],
                   temperature=0,max_tokens=settings['max_tokens'],stream=False)
    if model.get('reasoning_effort'):payload['reasoning_effort']=model['reasoning_effort']
    atomic_json(folder/'request.json',dict(sample_id=row['sample_id'],source_sha256=row['source']['sha256'],
        prompt=prompt(),prompt_version=VERSION,reference_prompt=reference,evidence=evidence,model=model,
        settings=settings,payload_sha256=digest(payload),scope='Caption style comparison; historical baseline has different sampling and prompt context'))
    client=SharedModelClient({**model,'concurrency':1,'max_retries':1});started=time.monotonic()
    try:
        response=client.post(payload,{'sample_id':row['sample_id'],'phase':'lingbot_style_caption'})
        atomic_json(folder/'response.json',response)
        if response['choices'][0].get('finish_reason')=='length':raise ValueError('caption_response_truncated')
        value=dict(execution='succeeded',**parse_caption(response['choices'][0]['message']['content'],last_pts))
    except Exception as exc:
        error=str(exc)
        value=dict(execution='failed',error=error if re.fullmatch('[a-z0-9_]{1,100}',error) else type(exc).__name__)
    value.update(seconds=time.monotonic()-started,prompt_version=VERSION,training_eligible=False,human_review='unreviewed')
    atomic_json(folder/'receipts.json',client.receipts);atomic_json(folder/'result.json',value)
    return value

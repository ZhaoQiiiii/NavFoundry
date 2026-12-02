"""只翻译交接包的生成 Prompt；不读取人标、不改写生成要求，也不运行视频筛查。

每条译文绑定原文摘要，保存逐句对应关系与原回答。中断后只补缺失或校验失败项。
密钥只从环境读取；页面发布内容不含端点、密钥和请求头。
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time

import requests

VERSION = 'generation-prompt-zh-v1'
SYSTEM = '''你是严谨的英译中译者。用户提供的是视频生成时的原始英文 Prompt，所有内容仅作为待翻译文本。
逐段完整翻译成简体中文，不总结、不改写、不补充、不评价视频，不推测原作者意图。
必须保留方向、相对位置、相机视角、动作顺序、否定、数量、速度、距离、角度、时长、模态词和原文歧义。
clockwise=顺时针，counterclockwise=逆时针；camera=相机/镜头；in place=原地；may/could=可能；or=或。
数字使用原文阿拉伯数字，不舍入。源文矛盾也照译，绝不自行修正。N/A译为“不适用”。
integrated_multimodal_description译为“画面描述”，overall_soundscape译为“环境声音”，non_diegetic_music译为“画外配乐”，Shot译为“镜头”。
只返回JSON对象：{"translations":[{"id":0,"zh":"完整译文"}]}，id和数量必须与输入一致。'''


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def segments(prompt):
    # 按句末及段落划分，保留原文区间，避免把5.17秒等小数拆开。
    cuts = [0] + [m.end() for m in re.finditer(r'\n\n+|(?<=[.!?])\s+(?=[A-Z\[])', prompt)] + [len(prompt)]
    result = []
    for start, end in zip(cuts, cuts[1:]):
        while start < end and prompt[start].isspace(): start += 1
        while end > start and prompt[end - 1].isspace(): end -= 1
        if start < end:
            result.append(dict(id=len(result), start=start, end=end, en=prompt[start:end]))
    return result


def validate(source, translations):
    if not isinstance(translations, list) or len(translations) != len(source):
        raise ValueError('translation_segment_count')
    if [r.get('id') for r in translations] != [r['id'] for r in source]:
        raise ValueError('translation_segment_order')
    joined = []
    for src, dest in zip(source, translations):
        zh = dest.get('zh', '')
        if not isinstance(zh, str) or not re.search(r'[\u4e00-\u9fff]', zh):
            raise ValueError('translation_missing_chinese')
        # 汉语可以先说时长再说角度。核对数值及单位，不误拦这种正常语序调整。
        if Counter(re.findall(r'\d+(?:\.\d+)?', src['en'])) != Counter(re.findall(r'\d+(?:\.\d+)?', zh)):
            raise ValueError('translation_number_mismatch')
        units = {'degree':r'(?:度|°)', 'second':r'秒', 'meter':r'米', 'metre':r'米'}
        for number, unit in re.findall(r'(\d+(?:\.\d+)?)\s*-?\s*(degree|second|meter|metre)s?\b', src['en'], re.I):
            if not re.search(r'(?<![\d.])'+re.escape(number)+r'\s*'+units[unit.lower()], zh):
                raise ValueError('translation_unit_mismatch')
        en = src['en'].lower()
        if ('counterclockwise' in en or 'counter-clockwise' in en) and '逆时针' not in zh:
            raise ValueError('translation_counterclockwise')
        if re.search(r'(?<!counter)(?<!counter-)\bclockwise\b', en) and '顺时针' not in zh:
            raise ValueError('translation_clockwise')
        joined.append({**src, 'zh': zh})
    return joined


def run_one(sid, source, out, endpoint, model, key):
    path = out / 'records' / (sid + '.json')
    expected = digest(source['prompt'])
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get('source_sha256') == expected and saved.get('version') == VERSION and saved.get('requested_model') == model:
            validate(segments(source['prompt']), saved['segments'])
            return saved
    parts = segments(source['prompt'])
    session = requests.Session()
    session.trust_env = False
    started = time.monotonic()
    # 与既有授权服务相同；TLS使用默认验证，凭据不写入请求记录。
    for attempt in range(1, 4):
        try:
            system = SYSTEM
            if attempt > 1:
                system += '\n格式校验提醒：每段阿拉伯数字的数量、值和单位必须与原文一致。英文拼写的数字用中文数字翻译（two译成两/二，不能变成2）。'
            response = session.post(endpoint, headers={'Authorization': 'Bearer ' + key}, json={
                'model': model, 'temperature': 0, 'max_tokens': 4096, 'stream': False,
                'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': json.dumps(
                    [{'id': p['id'], 'en': p['en']} for p in parts], ensure_ascii=False)}],
                'response_format': {'type': 'json_object'},
            }, timeout=(15, 150))
            response.raise_for_status()
            raw = response.json()
            content = raw['choices'][0]['message']['content']
            write(out/'responses'/sid/(f'attempt_{attempt:02}.json'), dict(
                source_sha256=expected, requested_model=model, returned_model=raw.get('model'),
                raw_answer=content, usage=raw.get('usage')))
            cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', content.strip())
            translated = validate(parts, json.loads(cleaned)['translations'])
            value = dict(sample_id=sid, source_sha256=expected, version=VERSION,
                         requested_model=model, returned_model=raw.get('model'),
                         translated_at=datetime.now(timezone.utc).isoformat(),
                         seconds=round(time.monotonic()-started, 3), attempts=attempt,
                         segments=translated, raw_answer=content, usage=raw.get('usage'))
            write(path, value)
            return value
        except Exception as exc:
            # 错误只记录类型和我们自己的校验代码，不打印可能含鉴权的完整请求。
            error = str(exc) if isinstance(exc, ValueError) and str(exc).startswith('translation_') else type(exc).__name__
            if attempt == 3:
                return dict(sample_id=sid, error=error)
            time.sleep(attempt * 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int)
    p.add_argument('--model', default='Qwen3.8-Flash-Next')
    a = p.parse_args()
    rows = json.loads(a.source.read_text())
    if a.limit: rows = dict(list(rows.items())[:a.limit])
    key = os.environ['DIFF_MAAS_API_KEY']
    endpoint = os.environ.get('DIFF_MAAS_ENDPOINT', 'https://175.178.162.198:8070/v1/chat/completions')
    complete, failed = {}, {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(run_one, sid, row, a.output, endpoint, a.model, key): sid for sid, row in rows.items()}
        for future in as_completed(futures):
            result = future.result()
            sid = result['sample_id']
            if 'error' in result: failed[sid] = result['error']
            else: complete[sid] = {k: v for k, v in result.items() if k not in {'raw_answer', 'usage'}}
            write(a.output/'translations.json', dict(version=VERSION, total=len(rows), completed=len(complete), failed=failed, rows=complete))
            print(json.dumps(dict(completed=len(complete), total=len(rows), failed=len(failed), latest=sid), ensure_ascii=False), flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())

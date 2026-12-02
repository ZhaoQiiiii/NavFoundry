"""发布可逐条阅读的中文生成 Prompt 和原人标；严格按样本 ID 与原文摘要关联。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from common.storage.local import atomic_bytes, atomic_json, digest
from web.backend.resources import asset_path, page_path
from web.backend.translate_generation_prompts import segments, validate, VERSION

# 原文反复出现的摄影术语统一译法，避免把live-action误读成“画面必须有人”。
# 只替换完整匹配的这一句，原模型译文与原回答仍保留在records中。
GLOSSARY = {
    'integrated_multimodal_description: [Shot 1] Live-action first-person UAV camera view.':
    '画面描述：[镜头 1] 实拍风格的第一人称无人机相机视角。',
    'The camera then executes a continuous, smooth backward translation, moving straight away from the object without rotating or changing focal length.':
    '随后，相机连续、平稳地向后平移，沿直线远离该物体；全程不旋转，也不改变焦距。',
    'No cuts or external views of the drone are shown.':
    '全程不切镜，也不出现从外部拍摄无人机的画面。',
}


EARLY_VERSIONS = {
    'generation_screening': 'Qwen3.6 · 初版指令检查',
    'early_caption_audit': '早期 Caption 与多段画面检查',
}

RECOVERED_DEEPSEEK = {
    'deepseek_pilot6': 'DeepSeek1017 · 最早 6 条先行试验',
    'deepseek_pilot_v4': 'DeepSeek1017 · V4 小批试验',
    'deepseek_pilot_v5': 'DeepSeek1017 · V5 小批试验',
    'deepseek_caption_comparison': 'DeepSeek1017 · 新旧 Caption 对照',
}

LANE_LABELS = {
    'appearance': '出现与消失',
    'static_drift': '静物漂移',
    'deformation': '形变',
    'scene_change': '场景变化',
    'penetration': '穿透与碰撞',
}


def publish_recovered_deepseek(viewer, human_rows, recovered):
    """Import saved per-video outputs. Keep unfinished checks and the original captions."""
    sources = {row['sample_id']: row['source_sha256'] for row in human_rows}
    archives = {}
    for version in RECOVERED_DEEPSEEK:
        index = recovered / f'{version}.json'
        if not index.is_file():
            continue
        data = json.loads(index.read_text())
        samples = {}
        for row in data['rows']:
            sid = row['sample_id']
            if sid in samples or sources.get(sid) != row['source_sha256']:
                raise ValueError(f'recovered_video_mismatch:{version}:{sid}')
            identity = dict(sample_id=sid, source_sha256=row['source_sha256'])
            if version == 'deepseek_caption_comparison':
                caption = row['caption']
                samples[sid] = dict(
                    **identity, status='caption_ready' if caption['execution'] == 'succeeded' else caption['execution'],
                    caption_comparison=dict(old=row['old_caption'], new=caption.get('caption'),
                                            old_screening=row['old_screening']['status'],
                                            new_screening=row['new_screening']['status']),
                    record=dict(model=data['model'], caption=caption, old_screening=row['old_screening'],
                                new_screening=row['new_screening']))
                continue
            findings, lanes = [], {}
            for lane, output in row['lanes'].items():
                judgment = output.get('judgment', {})
                findings.append(dict(label=LANE_LABELS[lane],
                                     status=judgment.get('status', output['execution']),
                                     observation=judgment.get('reason') or output.get('error')))
                lanes[lane] = {key: value for key, value in output.items()
                               if key in ('execution', 'error', 'judgment', 'primary_judgment', 'recheck_judgment',
                                          'verification_execution')}
            samples[sid] = dict(**identity, status=row['status'], findings=findings,
                                record=dict(model=data['model'], all_checks_complete=row['all_checks_complete'], lanes=lanes))
        archives[version] = {'videos': list(samples.values())}
    for version, archive in archives.items():
        atomic_json(viewer / f'{version}.json', archive)


def publish_early_annotations(viewer, human_rows, manifest, audit_dir):
    """Import the two earlier task checks from the original handoff and audit export."""
    generation = {r['sample_id']: r for r in map(json.loads, manifest.read_text().splitlines())}
    audit = {r['sample_id']: r for r in json.loads((audit_dir / 'comparison_examples.json').read_text())}
    visual = {r['sample_id']: r for r in json.loads((audit_dir / 'visual_audit_summary.json').read_text())['samples']}
    originals, captions = [], []
    for human in human_rows:
        sid = human['sample_id']
        source = generation[sid]
        expected_video = manifest.parent / 'videos' / Path(source['video_path']).name
        if ((viewer / human['video_url']).resolve() != expected_video.resolve()
                or visual[sid]['source_sha256'] != human['source_sha256']
                or digest([source['instruction'], source['video_prompt'], source['prompt_id']]) != human['prompt_sha256']):
            raise ValueError(f'early_review_source_mismatch:{sid}')
        identity = dict(sample_id=sid, source_sha256=human['source_sha256'])
        screening = source['visual_screening']
        originals.append(dict(**identity, status=screening['review']['assessment'],
                              notes=screening['review'].get('reason', ''), record=screening))
        result = audit[sid]
        captions.append(dict(**identity, status=result['current'], notes=result['caption'],
                             issue_labels=visual[sid]['visual_issues'],
                             record={'task_check': result, 'visual_check': visual[sid]}))
    for version, rows in zip(EARLY_VERSIONS, (originals, captions)):
        atomic_json(viewer / f'{version}.json', {'videos': rows})


def archived_annotations(viewer, human_rows):
    """Index existing results for the same video bytes. Load full findings on demand."""
    manifest = viewer / 'book_manifest.json'
    pages = json.loads(manifest.read_text())['pages'] if manifest.is_file() else []
    titles = {page['id']: page['title'] for page in pages if page['id'] != 'original'}
    for version, title in (EARLY_VERSIONS | RECOVERED_DEEPSEEK).items():
        if (viewer / f'{version}.json').is_file():
            titles[version] = title
    for path in sorted(viewer.glob('local_v*.json')):
        if re.fullmatch(r'local_v\d+_[a-d]', path.stem):
            titles.setdefault(path.stem, None)
    sources = {row['sample_id']: row['source_sha256'] for row in human_rows}
    versions = []
    for version, title in titles.items():
        archive = json.loads((viewer / f'{version}.json').read_text())
        samples = {}
        for row in archive['videos']:
            sid = row['sample_id']
            if sid not in sources or row.get('source_sha256') != sources[sid]:
                raise ValueError(f'archived_video_mismatch:{version}:{sid}')
            samples[sid] = {
                'status': row['status'],
                'reasons': row.get('issue_labels', []),
            }
        versions.append({'id': version, 'title': title or archive['title'], 'samples': samples})
    return versions


def publish(viewer, translation_root, allow_partial=False, generation_manifest=None, early_audit=None,
            recovered_deepseek=None):
    viewer = viewer.resolve()
    prompts = json.loads((viewer/'original_review_prompts.json').read_text())
    human = json.loads((viewer/'live_human_compare.json').read_text())
    if len(human['rows']) != len(prompts) or {r['sample_id'] for r in human['rows']} != set(prompts):
        raise ValueError('human_prompt_population_mismatch')
    rows, translations, missing = [], {}, []
    for r in human['rows']:
        sid = r['sample_id']; p = prompts[sid]
        if digest([p['instruction'], p['prompt'], p['prompt_id']]) != r['prompt_sha256'] or p['instruction'] != r['human']['prompt']:
            raise ValueError('source_prompt_mismatch:'+sid)
        record = translation_root/'records'/(sid+'.json')
        translated = None
        if record.exists():
            saved = json.loads(record.read_text())
            sha = hashlib.sha256(p['prompt'].encode()).hexdigest()
            if saved['source_sha256'] != sha or saved['sample_id'] != sid or saved['version'] != VERSION:
                raise ValueError('translation_identity_mismatch:'+sid)
            checked = validate(segments(p['prompt']), saved['segments'])
            # 不仅验证句数；每句英文和位置必须属于这条原 Prompt。
            if any(any(a[k] != b[k] for k in ('en', 'start', 'end')) for a,b in zip(checked,saved['segments'])):
                raise ValueError('translation_source_segments_changed:'+sid)
            for part in checked:
                if part['en'] in GLOSSARY:
                    part['model_zh'] = part['zh']
                    part['zh'] = GLOSSARY[part['en']]
                    part['translation_note'] = '摄影术语或否定句校订'
            translated = dict(segments=checked, model=saved['returned_model'], source_sha256=sha)
            translations[sid] = translated
        else:
            missing.append(sid)
        if not (viewer/r['video_url']).is_file(): raise ValueError('source_video_missing:'+sid)
        # 首帧文件名来自人标记录，不能把 Prompt ID 当作首帧文件 ID。
        poster='h3_original/'+r['human']['poster']
        rows.append(dict(sample_id=sid, human=r['human'], **p, video_url=r['video_url'],
                         poster_url=poster if (viewer/poster).is_file() else '', translation=translated))
    if missing and not allow_partial: raise ValueError('translations_incomplete:'+str(len(missing)))
    if generation_manifest and early_audit:
        publish_early_annotations(viewer, human['rows'], generation_manifest, early_audit)
    if recovered_deepseek:
        publish_recovered_deepseek(viewer, human['rows'], recovered_deepseek)
    archives = archived_annotations(viewer, human['rows'])
    atomic_json(viewer/'prompt_human_archives.json', archives)
    atomic_json(viewer/'prompt_human.json',dict(rows=rows,reasons=human['human_reasons'],
                total=len(rows),translated=len(translations),missing=missing,
                updated_at=datetime.now(timezone.utc).isoformat()))
    atomic_json(viewer/'prompt_human_translations.json', translations)
    atomic_bytes(viewer/'prompt_human.html',page_path('prompt_human.html').read_bytes())
    for name in ['prompt_human_models.js','original_live_review.js']:
        atomic_bytes(viewer/name,asset_path(name).read_bytes())
    # 给原人标页加明显入口；统计、原标注与历史模型结果保持各自原数据。
    for name in ['original.html','index.html']:
        path=viewer/name
        s=path.read_text()
        if 'id="prompt-human-entry"' not in s:
            s=s.replace('</header>','<p id="prompt-human-entry"><a href="prompt_human.html">看中文生成 Prompt，逐条对照人工标注 →</a></p></header>',1)
            atomic_bytes(path,s.encode())
    report=dict(samples=len(rows),translated=len(translations),source_links_verified=len(rows),
                sentence_pairs=sum(len(t['segments']) for t in translations.values()),missing=missing)
    atomic_json(translation_root/'publication_verification.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--viewer',type=Path,required=True)
    p.add_argument('--translations',type=Path,required=True)
    p.add_argument('--allow-partial',action='store_true')
    p.add_argument('--generation-manifest',type=Path)
    p.add_argument('--early-audit',type=Path)
    p.add_argument('--recovered-deepseek',type=Path)
    a=p.parse_args()
    if bool(a.generation_manifest) != bool(a.early_audit):
        p.error('--generation-manifest and --early-audit must be supplied together')
    print(json.dumps(publish(a.viewer,a.translations,a.allow_partial,a.generation_manifest,a.early_audit,
                             a.recovered_deepseek),ensure_ascii=False))

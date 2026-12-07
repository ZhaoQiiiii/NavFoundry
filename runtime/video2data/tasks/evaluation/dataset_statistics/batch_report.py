"""批次统计只读已有证据，不启动任何算子。

将计划配额、已发布数量、模型结果、轨迹、耗时、验收状态分别统计。
正式批次与讲解回归样例分开计数；图像序列数量不冒充独立采集航次。
verification_checked_at 表示已有验收记录时间，不是实时服务健康检查。
"""
import argparse
from collections import Counter
from pathlib import Path

from video2data.common.storage.local import atomic_json, read_json
from video2data.configs.sections import load_batch_plan
import json


def summarize(plan):
    base = Path(load_batch_plan(plan)['root'])
    groups = []; formal_hashes = set()
    for job in read_json(base / 'jobs.json')['jobs']:
        root = Path(job['root']); run = root / 'runs' / job['run_id']
        status = read_json(root / 'batch_status.json') if (root / 'batch_status.json').exists() else {}
        item = dict(name=job['name'], input_samples=job['input_count'], run_id=job['run_id'],
                    status=status.get('status', 'not_started'), published=False,
                    stage_seconds={r['stage']: r['seconds'] for r in status.get('receipts', [])})
        if (run / 'publication.json').exists():
            receipt = read_json(run / 'publication.json')
            folder = root / 'published' / receipt['dataset_version']
            manifest = read_json(folder / 'dataset_manifest.json')
            if manifest['run_id'] != job['run_id']: raise ValueError('publication_run_mismatch')
            rows = [json.loads(line) for line in (folder / 'samples.jsonl').read_text().splitlines() if line.strip()]
            verification = run / 'reports/verification.json'
            v = read_json(verification) if verification.exists() else {}
            annotations = [a for r in rows for a in r.get('qwen', {}).get('results', [])]
            segments = [s for r in rows for s in r.get('segments', {}).get('segments', [])]
            decisions = Counter(a.get('effective_decision', 'unknown') for r in rows
                                for a in r.get('semantic_gate', {}).get('results', []))
            if job['name'] != 'showcase': formal_hashes.update(r['source']['sha256'] for r in rows)
            sources = Counter(r['source'].get('source_kind', 'legacy_not_recorded') for r in rows)
            native = [r for r in rows if r['source'].get('source_kind') == 'native_image_sequence_rendered_for_review']
            item.update(published=True, dataset_version=manifest['dataset_version'], published_path=str(folder),
                source_types=dict(sources), unique_source_files=len({r['source']['sha256'] for r in rows}),
                native_sequence_count=len(native), native_source_episodes=len({r['source'].get('source_episode') for r in native}),
                analysis_windows=sum(len(r.get('analysis', {}).get('windows', [])) for r in rows),
                shot_candidates=sum(len(r.get('analysis', {}).get('scene_candidates', [])) for r in rows),
                shot_candidate_methods=dict(Counter(m for r in rows for c in r.get('analysis', {}).get('scene_candidates', []) for m in c['detectors'])),
                exported_segments=len(segments), complete_captions=sum(bool(a.get('observation', {}).get('caption')) for a in annotations),
                annotation_states=dict(Counter(a.get('execution', 'not_executed') for a in annotations)),
                annotation_errors=dict(Counter(str(a.get('error') or a.get('reason') or 'unspecified') for a in annotations if a.get('execution') != 'succeeded')),
                semantic_decisions=dict(decisions), trajectory_samples=sum(bool(r.get('source_pose', {}).get('rows')) or
                    any(s.get('execution') == 'succeeded' and s.get('rows') for s in r.get('vipe', {}).get('shots', [])) for r in rows),
                validation_passed=v.get('full_plan_complete') is True, pending_lineage=v.get('pending_events'),
                lineage=v.get('lineage'), verification_checked_at=v.get('checked_at'), training_eligible=manifest.get('training_eligible') is True)
        groups.append(item)
    return dict(datasets=groups, formal_published_unique_source_files=len(formal_hashes), input_samples=sum(x['input_samples'] for x in groups),
                published_samples=sum(x['input_samples'] for x in groups if x['published']),
                all_validated=bool(groups) and all(x.get('validation_passed') for x in groups),
                count_note='讲解样例与正式批次分开计数；图像序列数不等于独立航次。人工审核与训练准入另计。')


def main():
    import json
    parser = argparse.ArgumentParser(); parser.add_argument('--plan', required=True); parser.add_argument('--output')
    args = parser.parse_args(); report = summarize(args.plan)
    if args.output: atomic_json(Path(args.output), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()

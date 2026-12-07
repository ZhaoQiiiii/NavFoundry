"""接同事交付的 video_report：只读原件，输出已有管线的 inputs 和批次计划。

manifest 是接入范围，目录里未列出的旧视频只记入审计。原始 instruction
作为生成意图；visual_screening 只留在来源记录里，不作为这次标注的答案。
本模块不生成视频、不执行报告里的脚本，也不补造历史生成的血缘事件。
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from video2data.common.storage.local import atomic_json, sha256


def prepare(report, output, process_root, template, namespace_prefix):
    report, output = Path(report).resolve(), Path(output).resolve()
    manifest = report / 'manifest.jsonl'
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('empty_report')
    groups = defaultdict(list); seen = set(); expected = set(); titles = {}
    output.mkdir(parents=True, exist_ok=False)
    for row in rows:
        sid, task = row['sample_id'], row['task_id']
        if sid in seen or not re.fullmatch(r'[a-z0-9_]{1,120}', sid) or not re.fullmatch(r'[a-z0-9_]{1,80}', task):
            raise ValueError('invalid_or_duplicate_report_id')
        seen.add(sid)
        # 交付清单可能记录另一台服务器的绝对路径，只在包内 videos/ 查同名文件。
        name = Path(row['video_path']).name
        path = report / 'videos' / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != (report/'videos').resolve():
            raise ValueError('report_video_missing_or_unsafe')
        expected.add(name)
        meta = output / 'records' / (sid + '.json')
        atomic_json(meta, row)
        spec = row.get('spec', {}); titles[task] = spec.get('name_zh', task)
        groups[task].append(dict(sample_id=sid, kind='generated', dataset='internal_nav_h3',
            display_name=titles[task]+' · '+spec.get('environment','未知场景')+' · '+sid[-8:],
            source_kind='generated_video', path=str(path), sha256=sha256(path),
            origin_uri=row['video_path'], source_manifest_sha256=sha256(manifest),
            source_episode=row.get('scene_group_id'), scene_group_id=row.get('scene_group_id'),
            instruction=row.get('instruction'), task_id=task,
            intended_motion=spec.get('motion_variant'), generation_id=row.get('generation_id'),
            prompt_id=row.get('prompt_id'), generation_metadata_status='provided_unverified_history',
            generation=dict(task_id=task, prompt=row.get('video_prompt'), seed=spec.get('seed'),
                parameters=row.get('generation_config'), generation_id=row.get('generation_id')),
            rights_status='user_supplied_internal_review', human_review_status='pending',
            training_eligible=False, motion_ground_truth=False,
            sidecars=[dict(path=str(meta),sha256=sha256(meta),role='generation_record')]))
    datasets=[]
    for task, inputs in groups.items():
        # 与已有调度合同一致，每组不超过 64。一个任务较大时分批，不改变视频本身。
        for offset in range(0,len(inputs),64):
            name=task if len(inputs)<=64 else task+'_'+str(offset//64+1)
            target=output/'inputs'/(name+'.json')
            atomic_json(target,dict(inputs=inputs[offset:offset+64]))
            datasets.append(dict(name=name,display_name=titles[task],inputs=str(target),
                namespace=namespace_prefix+'_'+name,pi3_sampling=dict(max_frames=192)))
    audit=dict(manifest_sha256=sha256(manifest),sample_count=len(rows),
        task_counts=dict(Counter(r['task_id'] for r in rows)),
        unlisted_videos=sorted(p.name for p in (report/'videos').glob('*.mp4') if p.name not in expected),
        historical_screening=dict(Counter(r.get('visual_screening',{}).get('review',{}).get('assessment','missing') for r in rows)),
        historical_results_used_as_current=False,training_eligible=False)
    atomic_json(output/'import_audit.json',audit)
    atomic_json(output/'plan.json',dict(root=str(Path(process_root).resolve()),template=str(Path(template).resolve()),datasets=datasets))
    return audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('report','output','process-root','template','namespace-prefix'):p.add_argument('--'+key,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.report,a.output,a.process_root,a.template,a.namespace_prefix),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

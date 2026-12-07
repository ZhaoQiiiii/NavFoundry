"""Read-only pre-publication previews, restricted to receipt-listed files."""
from video2data.common.storage.local import read_json, safe_child, sha256
from video2data.common.utils.timing import report
from video2data.tasks.registry import VIDEO_ORDER
from video2data.workflows.web_video_to_dataset.manual import run_path, stage_name


def recorded_prefix(root, run_id, stage):
    stage = stage_name(stage)
    if stage == 'publish':
        raise ValueError('use_published_catalog')
    run = run_path(root, run_id)
    rows, files, duplicates = [], {}, {}
    for name in VIDEO_ORDER[:VIDEO_ORDER.index(stage)+1]:
        receipt = read_json(run/'stages'/(name+'.state.json'))
        manifest = run/'stages'/(name+'.json')
        if receipt.get('manifest_sha256') != sha256(manifest):
            raise ValueError('changed_stage_manifest')
        value = read_json(manifest)
        for entry in value['files']:
            if entry['path'] in files and files[entry['path']] != entry:
                raise ValueError('conflicting_stage_file')
            files[entry['path']] = entry
        if name == 'duplicates':
            duplicates = value['value']
        elif isinstance(value['value'], list):
            rows = value['value']
    return run, rows, files, duplicates


def preview(root, run_id, stage):
    stage = stage_name(stage)
    run, rows, files, duplicates = recorded_prefix(root, run_id, stage)
    spans = report(run/'timing/spans.jsonl').get('records', [])
    measured = [r for r in spans if r['kind'] == 'stage'
                and (r['labels'].get('name') or r['labels'].get('name_key')) == stage]
    return dict(stage=stage, rows=rows, files=list(files.values()), duplicates=duplicates,
                seconds=sum(r['seconds'] for r in measured) if measured else None,
                time_scope='本阶段合计（含框架读写）', published=False, training_eligible=False)


def preview_file(root, run_id, stage, relative):
    run, _, files, _ = recorded_prefix(root, run_id, stage)
    if relative not in files:
        raise ValueError('file_not_in_stage')
    path = safe_child(run, relative)
    entry = files[relative]
    if path.stat().st_size != entry['size'] or sha256(path) != entry['sha256']:
        raise ValueError('changed_stage_artifact')
    return path

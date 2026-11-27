"""Freeze verified generation inputs and label-free, native-resolution evidence.

This imports existing decoded frames; it never regenerates or rewrites videos.
The coordinator's old manifest may contain human labels, so only an explicit
allowlist is copied into the new model-visible contract.
"""
from collections import Counter
import json
from pathlib import Path
import shutil

from common.storage.local import atomic_json, atomic_bytes, digest, sha256

CODE_FILES = [
    'common/inference/codex_cli.py', 'common/inference/gateway.py',
    'common/storage/local.py',
    'drone_pipeline/tasks/processing/filter/prompt_video_evidence.py',
    'drone_pipeline/tasks/annotation/vlm_caption/prompt_video_screening.py',
    'drone_pipeline/tasks/evaluation/dataset_statistics/prompt_video_screening.py',
    'drone_pipeline/workflows/web_video_to_dataset/prompt_video_screening.py',
]
LABEL_KEYS = {'human', 'human_status', 'reviewer', 'feedback', 'ground_truth',
              'original_reasons', 'retained_reason_codes', 'prior_results'}


def assert_blind(value):
    if isinstance(value, dict):
        if LABEL_KEYS.intersection(value):
            raise ValueError('human_or_historical_labels_in_model_input')
        for item in value.values():
            assert_blind(item)
    elif isinstance(value, list):
        for item in value:
            assert_blind(item)


def code_identity(repo):
    return digest({name: sha256(Path(repo)/name) for name in CODE_FILES})


def freeze(root, evidence_path, generation_path, repo):
    """Create a new immutable run contract after checking all source/frame hashes."""
    root, repo = Path(root).resolve(), Path(repo).resolve()
    evidence_path, generation_path = Path(evidence_path).resolve(), Path(generation_path).resolve()
    if (root/'FROZEN.json').exists():
        return verify_frozen(root, check_images=True)
    if root.exists() and any(root.iterdir()):
        raise ValueError('new_experiment_directory_required')
    original = [json.loads(s) for s in generation_path.read_text().splitlines() if s.strip()]
    source = [json.loads(s) for s in evidence_path.read_text().splitlines() if s.strip()]
    by_id = {r['sample_id']: r for r in original}
    if len(original) != 360 or len(source) != 360 or len(by_id) != 360 or {r['sample_id'] for r in source} != set(by_id):
        raise ValueError('expected_same_360_unique_samples')
    rows = []
    from PIL import Image
    for old in source:
        sid = old['sample_id']; generation = by_id[sid]
        if sha256(old['source_video']) != old['source_sha256']:
            raise ValueError('source_video_hash_mismatch')
        if any(old[k] != generation[k] for k in ['instruction', 'video_prompt', 'prompt_id']):
            raise ValueError('generation_prompt_mismatch')
        frames = []
        for frame in old['frames']:
            path = (evidence_path.parent/frame['path']).resolve()
            if sha256(path) != frame['sha256']:
                raise ValueError('source_frame_hash_mismatch')
            with Image.open(path) as image:
                if image.size != (frame['width'], frame['height']):
                    raise ValueError('source_frame_resolution_mismatch')
            frames.append({**frame, 'path': str(path)})
        if frames[0]['source_frame'] != 0 or frames[-1]['source_frame'] != old['source_frame_count']-1:
            raise ValueError('true_endpoints_missing')
        ids = {f['frame_id'] for f in frames}
        windows = old['windows']
        if set(f for w in windows for f in w['frame_ids']) != ids:
            raise ValueError('window_coverage_incomplete')
        if any(w['end_s']-w['start_s'] > 4.00001 for w in windows):
            raise ValueError('window_too_long')
        if any(abs(b['start_s']-(a['start_s']+3)) > .00001 for a,b in zip(windows, windows[1:])):
            raise ValueError('window_overlap_not_one_second')
        row = {k: old[k] for k in ['sample_id', 'source_video', 'source_sha256',
                    'source_frame_count', 'source_fps', 'instruction', 'video_prompt', 'prompt_id']}
        row.update(task_id=generation['task_id'], scene_group_id=generation['scene_group_id'],
            task_spec={k: generation['spec'][k] for k in
                ['task_id', 'motion_variant', 'motion_description', 'coordinate_convention', 'environment']},
            duration_s=float(generation['file_check']['stream']['duration']),
            last_frame_pts_s=frames[-1]['pts_s'], frames=frames, windows=windows,
            generation_mode='t2v', first_frame_origin='extracted_from_generated_video',
            reference_image_status='not_available_no_i2v_reference_established',
            prompt_verification='exact_match_to_original_generation_manifest',
            prompt_sha256=digest([generation['instruction'], generation['video_prompt'], generation['prompt_id']]))
        assert_blind(row)
        rows.append(row)
    root.mkdir(parents=True)
    manifest = root/'input.jsonl'
    atomic_bytes(manifest, ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows).encode())
    from drone_pipeline.tasks.annotation.vlm_caption import prompt_video_screening as protocol
    atomic_json(root/'protocol.json', dict(version=protocol.VERSION,
        phases={p: protocol.system_prompt(p) for p in ['prompt','physical']},
        checks=protocol.CHECKS, categories=protocol.CATEGORIES,
        model_targets=protocol.MODELS, source_cadence_fps=8,
        window_seconds=4, overlap_seconds=1,
        max_supplement_rounds=2, response_tokens=6000,
        human_confirmation_required=True, training_eligible=False))
    # A source snapshot prevents another task's later edits from changing a live run.
    snapshot = root/'code'
    for name in ['common','drone_pipeline','core','deploy']:
        source_dir = repo/name
        for p in source_dir.rglob('*'):
            if p.is_file() and p.suffix in {'.py','.json','.yaml','.yml'} and '__pycache__' not in p.parts:
                target = snapshot/p.relative_to(repo)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
    atomic_json(root/'FROZEN.json', dict(schema_version='prompt-video-freeze-v1',
        sample_count=len(rows), task_counts=dict(Counter(r['task_id'] for r in rows)),
        source_manifest_sha256=sha256(generation_path),
        evidence_source_sha256=sha256(evidence_path),
        input_sha256=sha256(manifest), protocol_sha256=sha256(root/'protocol.json'),
        code_sha256=code_identity(snapshot),
        frame_count=sum(len(r['frames']) for r in rows),
        windows=sum(len(r['windows']) for r in rows),
        labels_in_model_input=False, actual_model_calls=0,
        immutable_input=True, training_eligible=False))
    return verify_frozen(root, check_images=True)


def verify_frozen(root, check_images=False):
    root = Path(root)
    frozen = json.loads((root/'FROZEN.json').read_text())
    if sha256(root/'input.jsonl') != frozen['input_sha256'] or sha256(root/'protocol.json') != frozen['protocol_sha256']:
        raise ValueError('frozen_input_or_protocol_changed')
    if code_identity(root/'code') != frozen['code_sha256']:
        raise ValueError('frozen_runtime_changed')
    rows = [json.loads(s) for s in (root/'input.jsonl').read_text().splitlines()]
    assert_blind(rows)
    if len(rows) != 360 or len({r['sample_id'] for r in rows}) != 360:
        raise ValueError('frozen_sample_count_changed')
    if check_images:
        for row in rows:
            if sha256(row['source_video']) != row['source_sha256']:
                raise ValueError('frozen_video_changed')
            for frame in row['frames']:
                if sha256(frame['path']) != frame['sha256']:
                    raise ValueError('frozen_frame_changed')
    return frozen

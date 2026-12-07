"""R2V 的文件验收与现有基础画质算子接入，不把规则信号当语义合格。

此步骤不调用生成或视觉模型。可在生成尚未结束时反复运行，只扫描新文件。
最终 handoff 清单沿用 generation 合同；原位姿不会自动迁移到新画面。
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

from video2data.common.storage.local import atomic_json, read_json, sha256, digest


def selected_cases(root, plan):
    """保留原计划，只允许显式记录原因后取消尚未提交的项。"""
    path = root / 'selection_update.json'
    change = read_json(path) if path.exists() else {}
    excluded = set(change.get('not_submitted_case_ids', []))
    ids = {c['id'] for c in plan['cases']}
    if excluded and (not change.get('reason') or not excluded <= ids):
        raise ValueError('invalid_selection_change')
    for cid in excluded:
        if (root / 'cases' / cid / 'record.json').exists():
            raise ValueError('cannot_exclude_submitted_case:' + cid)
    return [c for c in plan['cases'] if c['id'] not in excluded], change


def assess(root):
    from video2data.tasks.processing.filter.media_quality_filter import quality
    root = Path(root).resolve()
    plan = read_json(root / 'plan.json')
    assessed = []
    for case in plan['cases']:
        folder = root / 'cases' / case['id']
        if not (folder / 'record.json').exists():
            continue
        record = read_json(folder / 'record.json')
        if record['status'] != 'complete':
            continue
        paths = {'input': Path(case['reference']), 'output': folder / 'output.mp4'}
        expected = {'input': record['input_sha256'], 'output': record['output_sha256']}
        checks = {}
        for role, path in paths.items():
            if sha256(path) != expected[role]:
                raise ValueError('r2v_file_hash_changed:' + case['id'] + ':' + role)
            destination = folder / 'quality' / role
            receipt = destination / 'quality.json'
            if receipt.exists():
                result = read_json(receipt)
                if result['sha256'] != expected[role]:
                    raise ValueError('r2v_quality_cache_changed')
            else:
                started = time.monotonic()
                result = {'sha256': expected[role], 'operator': 'media_quality_filter.quality',
                          'result': quality({'path': str(path)}, destination, {}),
                          'role': role}
                result['elapsed_seconds'] = time.monotonic() - started
                atomic_json(receipt, result)
            checks[role] = result
        a, b = checks['input']['result'], checks['output']['result']
        comparison = {'case_id': case['id'], 'input_sha256': expected['input'],
                      'output_sha256': expected['output'],
                      'input_frames': a['frame_count'], 'output_frames': b['frame_count'],
                      'input_last_pts': a['pts'][-1], 'output_last_pts': b['pts'][-1],
                      'readable': a['readable'] and b['readable'],
                      'frame_count_equal': a['frame_count'] == b['frame_count'],
                      'semantic_review': 'not_automatically_approved',
                      'original_pose_labels_transferred': False, 'training_eligible': False}
        atomic_json(folder / 'quality' / 'comparison.json', comparison)
        assessed.append(comparison)
    atomic_json(root / 'quality_summary.json', {'rows': assessed, 'count': len(assessed),
        'note': '解码、帧数、亮度及帧差是基础质检；不能证明动作、结构或物理正确。'})
    return assessed


def generation_producer(record):
    """使用服务回执的模型或实际路由；缺字段不能默认标成2K增强。"""
    result=record.get('service_result') or {}
    model=result.get('model') or (record.get('actual_parameters') or {}).get('model')
    return 'MotionLab/' + (model or 'unreported')

def freeze(root):
    """只在所有计划项都有终态时冻结交接；失败项仍保留在批次记录。"""
    from video2data.common.contracts.manifest import validate_manifest
    root = Path(root).resolve()
    plan = read_json(root / 'plan.json')
    reviews = read_json(root / 'visual_reviews.json') if (root / 'visual_reviews.json').exists() else {}
    selected, change = selected_cases(root, plan)
    inputs, failures, sources, code_files = [], [], {}, []
    for case in selected:
        folder = root / 'cases' / case['id']
        p = folder / 'record.json'
        if not p.exists():
            raise ValueError('generation_not_terminal:' + case['id'])
        r = read_json(p)
        if r['status'] not in {'complete', 'failed'}:
            raise ValueError('generation_not_terminal:' + case['id'])
        sources[case['source_id']] = case['source_record']
        if r['status'] == 'failed':
            failures.append(case['id'])
            continue
        if sha256(folder / 'output.mp4') != r['output_sha256']:
            raise ValueError('output_changed')
        if not (folder / 'quality' / 'comparison.json').is_file():
            raise ValueError('quality_not_executed')
        if case['id'] not in reviews:
            raise ValueError('visual_review_not_recorded:' + case['id'])
        sidecars = [{'role':'generation_record','path':str(p),'sha256':sha256(p)}]
        caption_path=folder/'caption/caption.json'
        if plan.get('require_caption') and not caption_path.exists():
            raise ValueError('caption_not_complete:' + case['id'])
        if caption_path.exists():
            annotation=read_json(caption_path)
            if annotation.get('source_sha256') != r['output_sha256']:
                raise ValueError('caption_video_hash_mismatch')
            sidecars.append({'role':'caption','path':str(caption_path),'sha256':sha256(caption_path)})
        inputs.append({'sample_id': 'r2v_' + case['id'], 'kind': 'generated',
            'path': str(folder / 'output.mp4'), 'sha256': r['output_sha256'],
            'instruction': case['prompt_zh'], 'video_prompt': case['prompt'],
            'generation_id': r['job_id'], 'rights_status': 'internal_review_only',
            'generation': {'producer': generation_producer(r),
                'reference': case['reference'], 'reference_sha256': r['input_sha256'],
                'conditioning_image': case.get('conditioning_image'),
                'conditioning_image_sha256': r.get('conditioning_image_sha256'),
                'reference_images':case.get('reference_images'),
                'reference_image_sha256':r.get('reference_image_sha256'),
                'image_edit': case.get('image_edit'),
                'original_motion_supplied': r.get('original_motion_supplied',case.get('generation_mode') != 'i2av'),
                'source': case['source_record'], 'parameters': r['actual_parameters'],
                'server_result': str(folder / 'server_result.json'),
                'assistant_visual_review': reviews[case['id']],
                'motion_ground_truth': None, 'training_eligible': False},
            'sidecars': sidecars})
    source_manifest = root / 'source_manifest.json'
    source_payload = {'sources': list(sources.values())}
    if source_manifest.exists() and read_json(source_manifest) != source_payload:
        raise ValueError('source_manifest_changed')
    atomic_json(source_manifest, source_payload)
    snapshot = root / 'code_snapshot'
    for p in sorted(snapshot.glob('*.py')):
        code_files.append({'path': str(p), 'sha256': sha256(p)})
    if not code_files:
        raise ValueError('missing_executed_code_snapshot')
    image_mode = any(c.get('generation_mode') == 'i2av' for c in selected)
    payload = {'schema_version': 'r2v-quality-review-1',
        'producer_run_id': str(uuid.uuid5(uuid.NAMESPACE_URL, str(root))),
        'namespace': plan.get('namespace','R2V_Quality_20261105'), 'inputs': inputs,
        'source_manifest_sha256': sha256(source_manifest),
        'code_sha256': digest(code_files), 'code_manifest': code_files,
        'purpose': 'review', 'training_eligible': False, 'work_root': str(root),
        'stage_history': ((['prepare_reference_images','maas_ref2av_or_local_effect'] +
                           (['independent_caption'] if plan.get('require_caption') else []))
                          if plan.get('output_mode')=='direct_reference' else
                          ['prepare_conditioning_image', 'maas_i2av'] if image_mode else
                          ['prepare_reference', 'maas_regenerate']) + ['media_quality', 'visual_review'],
        'failed_case_ids': failures,
        'not_executed_case_ids': change.get('not_submitted_case_ids', []),
        'selection_change_reason': change.get('reason'),
        'files': [{'path': str(Path(i['path']).relative_to(root)),
                   'size': Path(i['path']).stat().st_size, 'sha256': i['sha256']} for i in inputs]}
    validate_manifest('generation', payload)
    path = root / 'generation_manifest.json'
    if path.exists() and read_json(path) != payload:
        raise ValueError('generation_manifest_is_immutable')
    atomic_json(path, payload)
    return path


def verify(root):
    """独立核对实物与收据，不以页面数字或 HTTP 200 代替验收。"""
    from video2data.common.contracts.manifest import validate_manifest
    root = Path(root).resolve()
    plan = read_json(root / 'plan.json')
    selected, change = selected_cases(root, plan)
    errors, rows = [], []
    seen = set()
    for c in selected:
        folder = root / 'cases' / c['id']
        try:
            r = read_json(folder / 'record.json')
            assert r['status'] == 'complete', 'not_complete'
            assert r['job_id'] not in seen, 'duplicate_job_id'
            seen.add(r['job_id'])
            assert sha256(Path(c['reference'])) == r['input_sha256'], 'input_hash_changed'
            assert sha256(Path(c['source_record']['path'])) == c['source_record']['source_sha256'], 'source_hash_changed'
            assert sha256(folder / 'output.mp4') == r['output_sha256'], 'output_hash_changed'
            raw = read_json(folder / 'server_result.json')
            assert raw['id'] == r['job_id'] and raw['status'] == 'complete', 'server_receipt_mismatch'
            assert raw['parameters'] == r['actual_parameters'], 'parameter_mismatch'
            if c.get('generation_mode') == 'postprocess':
                from video2data.tasks.processing.standardize.video_effect import effect_parameters
                local=read_json(folder/'effect_record.json')
                assert raw.get('local_processing') is True, 'local_effect_reported_as_model_generation'
                assert local['source_sha256']==r['input_sha256'], 'effect_input_changed'
                assert local['output_sha256']==r['output_sha256'], 'effect_output_changed'
                assert local['parameters']==effect_parameters(c['effect'],c['seed'],c['width'],c['height'])==raw['parameters'], 'effect_parameters_changed'
                assert raw['source_sha256']==r['input_sha256'], 'effect_receipt_source_mismatch'
            else:
                for key in ['width', 'height', 'fps', 'seed', 'prompt']:
                    assert raw['parameters'][key] == c[key], 'requested_parameter_mismatch:' + key
            if c.get('generation_mode') == 'ref2av':
                assert [sha256(Path(p)) for p in c['reference_images']]==r['reference_image_sha256'], 'reference_images_changed'
                assert raw.get('input_assets')==r['input_assets'], 'reference_assets_mismatch'
                assert raw['parameters']['task']=='ref2av', 'wrong_reference_task'
                for key in ['model','steps']:
                    assert raw['parameters'][key]==c[key], 'reference_parameter_mismatch:'+key
                frames=raw['parameters']['num_frames']
                if frames!=c['num_frames']:
                    assert (c['model']=='minimax-h3-pro5000-1-dynamic' and c['fps']==24
                            and c['num_frames']==361 and frames==362), 'unexpected_frame_adjustment'
                    accepted=read_json(folder/'submit_receipt.json')
                    assert accepted['parameters']==raw['parameters'], 'frame_adjustment_changed_after_submit'
                    assert r['parameter_adjustments']['num_frames']['actual']==362, 'unrecorded_frame_adjustment'
            if c.get('generation_mode') in {'ref2av','postprocess'}:
                streams=[s for s in r['output_probe']['streams'] if s.get('codec_type')=='video']
                expected_frames=raw['parameters']['num_frames'] if c.get('generation_mode')=='ref2av' else c['num_frames']
                assert len(streams)==1 and int(streams[0]['nb_read_frames'])==expected_frames, 'output_frame_count_mismatch'
                assert streams[0]['width']==c['width'] and streams[0]['height']==c['height'], 'output_dimensions_mismatch'
            if c.get('generation_mode') == 'i2av':
                assert sha256(Path(c['conditioning_image'])) == r['conditioning_image_sha256'], 'conditioning_image_changed'
                if c.get('source_before_edit'):
                    assert sha256(Path(c['source_before_edit'])) == c['source_before_edit_sha256'], 'before_edit_image_changed'
                    assert c['source_before_edit_sha256'] != r['conditioning_image_sha256'], 'edited_image_is_unchanged'
                assert raw.get('input_assets') == [r['input_asset']], 'conditioning_asset_mismatch'
                assert raw['parameters']['task'] == 'i2av', 'wrong_generation_task'
                for key in ['model', 'steps', 'num_frames']:
                    assert raw['parameters'][key] == c[key], 'image_parameter_mismatch:' + key
                streams = [s for s in r['output_probe']['streams'] if s.get('codec_type') == 'video']
                assert len(streams) == 1 and int(streams[0]['nb_read_frames']) == c['num_frames'], 'output_frame_count_mismatch'
            q = read_json(folder / 'quality' / 'comparison.json')
            assert q['readable'], 'decode_failed'
            assert q['input_sha256'] == r['input_sha256'] and q['output_sha256'] == r['output_sha256'], 'quality_hash_mismatch'
            if plan.get('require_caption'):
                caption=read_json(folder/'caption/caption.json')
                request=read_json(folder/'caption/request.json')
                original=read_json(folder/'caption/raw_response.json')
                assert caption['source_sha256']==request['source_sha256']==r['output_sha256'], 'caption_video_mismatch'
                assert caption['model']==original['model']==request['model'], 'caption_model_identity_mismatch'
                assert len(caption['caption'].strip())>=20, 'caption_missing'
            rows.append({'case_id': c['id'], 'job_id': r['job_id'], 'passed': True})
        except (OSError, ValueError, KeyError, AssertionError) as exc:
            errors.append({'case_id': c['id'], 'reason': str(exc)})
    path = root / 'generation_manifest.json'
    if path.exists():
        manifest = validate_manifest('generation', read_json(path))
        assert manifest['source_manifest_sha256'] == sha256(root / 'source_manifest.json'), 'source_manifest_changed'
        for row in manifest['code_manifest']:
            assert sha256(Path(row['path'])) == row['sha256'], 'executed_code_snapshot_changed'
    else:
        errors.append({'reason': 'generation_manifest_missing'})
    result = {'scope': '工程文件与收据验收，不是视觉效果通过率', 'total': len(plan['cases']),
              'verified': len(rows), 'all_complete': not errors and len(selected) == len(plan['cases']),
              'all_selected_complete': not errors,
              'not_executed_case_ids': change.get('not_submitted_case_ids', []),
              'selection_change_reason': change.get('reason'), 'errors': errors,
              'checked_at': time.time(), 'rows': rows}
    atomic_json(root / 'verification.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['assess', 'freeze', 'verify'])
    p.add_argument('--root', required=True)
    a = p.parse_args()
    result = {'assess': assess, 'freeze': freeze, 'verify': verify}[a.action](a.root)
    print(json.dumps(str(result) if isinstance(result, Path) else result, ensure_ascii=False, indent=2))
    if a.action == 'verify' and not result['all_selected_complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

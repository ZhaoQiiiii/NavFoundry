"""只发布白名单字段与本轮对照媒体。不会把登录信息、私有目录或 Cookie 发布出来。"""
import argparse
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from common.storage.local import read_json, atomic_json, sha256
from web.backend.resources import page_path


def public_timing(result):
    """公开模型与耗时，不发布服务端共享内存位置等内部运行信息。"""
    keys = ['model', 'task', 'inference_time_s', 'processing_time_s', 'queue_wait_s',
            'encoder_seconds', 'denoise_seconds', 'vae_seconds', 'packaging_time_s',
            'actual_denoiser_forwards', 'width', 'height', 'num_frames', 'fps', 'steps', 'seed']
    return {k: result[k] for k in keys if k in result}


def copy_once(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise ValueError('published_media_changed')
    else:
        shutil.copy2(source, destination)


def publish(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or root in output.parents:
        # Only the dedicated public directory may be served, never the run root.
        if output != root / 'public':
            raise ValueError('use_a_dedicated_public_directory')
    output.mkdir(parents=True, exist_ok=True)
    plan = read_json(root / 'plan.json')
    labels = read_json(root/'display_labels.json') if (root/'display_labels.json').exists() else {}
    reviews = read_json(root / 'visual_reviews.json') if (root / 'visual_reviews.json').exists() else {}
    change = read_json(root / 'selection_update.json') if (root / 'selection_update.json').exists() else {}
    rows = []
    for c in plan['cases']:
        folder = root / 'cases' / c['id']
        r = read_json(folder / 'record.json') if (folder / 'record.json').exists() else {'status': 'not_started'}
        if c['id'] in change.get('not_submitted_case_ids', []) and r['status'] == 'not_started':
            r = {'status': 'cancelled_before_submit', 'client_error': change['reason']}
        input_rel = 'media/' + c['source_id'] + '.mp4'
        copy_once(c['reference'], output / input_rel)
        row = {k: c[k] for k in ['id', 'category', 'category_label', 'source_id', 'source_label', 'prompt', 'prompt_zh', 'repeat_of']}
        row.update(reference_prompt_id=c.get('reference_prompt_id'),
                   source_caption=c.get('source_caption'),
                   original_prompt=c.get('original_prompt'),
                   prompt_adaptation=c.get('prompt_adaptation'),
                   reference_frame_times=c.get('reference_frame_times'),
                   reference_environment_excerpt=c.get('reference_environment_excerpt'),
                   change_request=labels.get(c['id']) or c.get('edit_prompt_zh') or c.get('change'))
        row.update(generation_mode=c.get('generation_mode','regenerate'),
                   preserve=c.get('preserve'),change=c.get('change'),effect=c.get('effect'))
        if plan.get('output_mode')=='direct_reference':
            base_record=Path(c['reference']).parent/'record.json'
            if base_record.exists():
                base=read_json(base_record)
                row.update(base_generation_seconds=base.get('elapsed_seconds'),base_generation_job_id=base.get('job_id'))
        row.update(status=r['status'], input=input_rel, video=None, job_id=r.get('job_id'),
            input_sha256=c['source_record']['reference_sha256'], output_sha256=r.get('output_sha256'),
            elapsed_seconds=r.get('elapsed_seconds'), parameters=r.get('actual_parameters'),
            parameter_adjustments=r.get('parameter_adjustments'),
            timing=public_timing(r.get('service_result') or {}), review=reviews.get(c['id']),
            source={k:c['source_record'].get(k) for k in ['archive', 'member', 'path', 'filter', 'start_s', 'duration_s', 'crop_xywh', 'note']},
            error=(r.get('service_error') or r.get('client_error')) if r['status'] != 'complete' else None,
            recovery_note=r.get('recovery_note') or ('下载或查询曾中断，已按原任务号恢复；下方总耗时包含中断等待。' if r['status'] == 'complete' and r.get('client_error') else None),
            quality=None)
        streams=(r.get('output_probe') or {}).get('streams', [])
        video_stream=next((s for s in streams if s.get('codec_type')=='video'), {})
        row['output_spec']={k:video_stream.get(k) for k in ['width','height','r_frame_rate','nb_read_frames']}
        row['output_spec']['duration_s']=(r.get('output_probe') or {}).get('format', {}).get('duration')
        if c.get('generation_mode')=='ref2av':
            row['reference_images']=[]
            for n,image in enumerate(c['reference_images']):
                rel=f"images/{c['id']}_reference_{n+1}.png"
                copy_once(image,output/rel);row['reference_images'].append(rel)
            row.update(actual_input_kind='reference_images',original_motion_supplied=False,
                       reference_image_sha256=r.get('reference_image_sha256'))
        if c.get('generation_mode')=='postprocess':
            row.update(actual_input_kind='video_postprocess',original_motion_supplied=True)
        if c.get('generation_mode') == 'i2av':
            image_rel = 'images/' + c['id'] + '.png'
            if Path(c['conditioning_image']).exists():
                copy_once(c['conditioning_image'], output / image_rel)
                row['conditioning_image'] = image_rel
            row.update(conditioning_image_sha256=r.get('conditioning_image_sha256') or c.get('conditioning_image_sha256'),
                       actual_input_kind='single_image', original_motion_supplied=False,
                       source_frame_index=c.get('source_frame_index'), original_source_pts_s=c.get('original_source_pts_s'))
            if c.get('source_before_edit'):
                original_rel = 'images/' + c['source_id'] + '_before_edit.png'
                copy_once(c['source_before_edit'], output / original_rel)
                row.update(source_before_edit=original_rel,
                           source_before_edit_sha256=c['source_before_edit_sha256'],
                           image_edit_method=c.get('image_edit', {}).get('method'))
                row['image_edit_prompt'] = c.get('image_edit', {}).get('prompt')
                edit_request = root / 'image_edit_request.json'
                if edit_request.exists():
                    row['image_edit_prompt'] = read_json(edit_request).get('prompt')
        if r['status'] == 'complete':
            row['video'] = 'media/' + c['id'] + '.mp4'
            copy_once(folder / 'output.mp4', output / row['video'])
            q = folder / 'quality' / 'comparison.json'
            if q.exists():
                row['quality'] = read_json(q)
            receipt = {'job_id': r['job_id'], 'parameters': r.get('actual_parameters'),
                       'requested_parameters':r.get('requested_parameters'),
                       'parameter_adjustments':r.get('parameter_adjustments'),
                       'timing': public_timing(r.get('service_result') or {}), 'input_sha256': r['input_sha256'],
                       'output_sha256': r['output_sha256'], 'training_eligible': False}
            receipt.update(generation_mode=c.get('generation_mode','regenerate'),
                           actual_input_kind=r.get('actual_input_kind','video'),
                           original_motion_supplied=r.get('original_motion_supplied',True),
                           reference_image_sha256=r.get('reference_image_sha256'))
            atomic_json(output / 'receipts' / (c['id'] + '.json'), receipt)
            row['receipt'] = 'receipts/' + c['id'] + '.json'
            caption = folder/'caption/caption.json'
            if caption.exists():
                annotation=read_json(caption)
                if annotation.get('source_sha256') != r['output_sha256']:
                    raise ValueError('published_caption_video_mismatch')
                row['caption']={k:annotation.get(k) for k in ['caption','short_caption','model','seconds','evidence_frames','anomalies']}
                caption_rel='captions/'+c['id']+'.json'
                copy_once(caption,output/caption_rel);row['caption_url']=caption_rel
            if c.get('generation_mode') == 'i2av':
                receipt.update(conditioning_image_sha256=r['conditioning_image_sha256'], actual_input_kind='single_image',
                               original_motion_supplied=False)
                atomic_json(output / row['receipt'], receipt)
            evidence = folder / 'visual_evidence.jpg'
            if evidence.exists():
                row['comparison_image'] = 'evidence/' + c['id'] + '.jpg'
                copy_once(evidence, output / row['comparison_image'])
        edit=c.get('image_edit',{})
        if edit.get('preview') and Path(edit['preview']).exists():
            rel='media/'+c['id']+'_modification_preview.mp4'
            copy_once(edit['preview'],output/rel);row['modification_video']=rel
            state_path=Path(edit['preview']).parent/'record.json'
            if state_path.exists():
                edit_record=read_json(state_path)
                row['modification_seconds']=edit_record.get('elapsed_seconds')
                row['modification_job_id']=edit_record.get('job_id')
                if r.get('status')=='complete' and (folder/'caption/caption.json').exists():
                    row['case_wall_seconds']=(folder/'caption/caption.json').stat().st_mtime-edit_record['started_at']
        rows.append(row)
    verification = read_json(root / 'verification.json') if (root / 'verification.json').exists() else None
    # 服务链路的排查结论单独展示；它不是生成效果通过的依据。
    diagnosis_path = root / 'diagnosis.json'
    diagnosis = read_json(diagnosis_path) if diagnosis_path.exists() else None
    if diagnosis:
        diagnosis = {k: diagnosis.get(k) for k in
                     ['title', 'route', 'verified', 'not_verified', 'next_change']}
    image_mode = any(c.get('generation_mode') == 'i2av' for c in plan['cases'])
    direct = plan.get('output_mode')=='direct_reference'
    public = {'title': plan.get('title', '参考视频增强 · 前后对照'), 'rows': rows, 'limits': plan['limits'],
              'model': 'MiniMax-H3' if image_mode or direct else 'Open-H3-Regenerate-2K', 'verification': verification,
              'model_note': plan.get('model_note'), 'image_mode': image_mode,
              'direct_reference_mode':direct,
              'studio_mode':plan.get('purpose')=='civilian_visual_review',
              'diagnosis': diagnosis,
              'comparison_note': plan.get('comparison_note'), 'selection_update': change,
              'reviewer_type': 'assistant_visual_review_not_human_acceptance',
              'require_caption': plan.get('require_caption', True),
              'purpose': '只评价生成画面质量；生成结果尚未进入训练集。'}
    if direct:
        public['purpose']=plan.get('public_purpose','独立游戏美术展示；不包含目标框、轨迹或识别训练标签。')
        public['exports']={'jsonl':'results.jsonl'}
        summary_path=root.parent/'summary.json'
        if summary_path.exists():
            summary=read_json(summary_path)
            observed=dict(Counter(r['review']['conclusion'] for r in rows if r.get('review')))
            if (summary['cases']!=len(rows) or summary['visual_review_counts']!=observed or
                sum(r['status']=='complete' for r in rows)!=summary['cases'] or
                sum(bool(r.get('caption')) for r in rows)!=summary['successful_captions']):
                raise ValueError('game_art_summary_is_stale')
            public['summary']=summary
            public['exports']['summary']='summary.json'
            atomic_json(output/'summary.json',summary)
        payload=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows)
        temporary=output/'results.jsonl.tmp';temporary.write_text(payload,encoding='utf-8')
        temporary.replace(output/'results.jsonl')
    atomic_json(output / 'data.json', public)
    shutil.copy2(page_path('r2v_quality.html'), output / 'index.html')
    return {'page': str(output / 'index.html'), 'cases': len(rows),
            'returned': sum(r['status'] == 'complete' for r in rows)}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); print(json.dumps(publish(a.root, a.output), ensure_ascii=False))

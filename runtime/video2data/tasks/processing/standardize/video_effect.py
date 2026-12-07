"""游戏美术成片的可重复成像效果；不调用生成模型，也不改写源文件。"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

from video2data.common.storage.local import atomic_json, digest, read_json, sha256


def effect_parameters(name, seed=42, width=768, height=432):
    """只允许本轮四种效果，避免把任意 FFmpeg 表达式当配置执行。"""
    effects = {
        'blur': {'filter': 'gblur=sigma=1.2', 'bitrate':6000000},
        'compression': {'filter': 'null', 'bitrate':160000},
        'noise': {'filter': f'noise=alls=12:allf=t+u:all_seed={int(seed)}', 'bitrate':6000000},
        'low_resolution': {'filter': f'scale={max(2,int(width)//4*2)}:{max(2,int(height)//4*2)}:flags=area,scale={int(width)}:{int(height)}:flags=bilinear', 'bitrate':6000000},
    }
    if name not in effects:
        raise ValueError('unsupported_video_effect')
    encoders=subprocess.check_output(['ffmpeg','-hide_banner','-encoders'],text=True)
    codec='libx264' if 'libx264 ' in encoders else 'h264_videotoolbox'
    return {'effect': name, 'seed': int(seed), 'encoder':codec, **effects[name]}


def apply_video_effect(source, folder, name, seed=42):
    """缓存绑定源视频、效果参数和 FFmpeg 版本；已完成项必须先验哈希。"""
    from video2data.workflows.generated_video_to_review.r2v_quality import probe

    source, folder = Path(source), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stream=next(s for s in probe(source)['streams'] if s['codec_type']=='video')
    parameters = effect_parameters(name, seed, stream['width'], stream['height'])
    version = subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0]
    identity = digest({'source_sha256': sha256(source), 'parameters': parameters,
                       'ffmpeg_version': version, 'operator_sha256': sha256(Path(__file__))})
    state = folder / 'effect_record.json'
    if state.exists():
        cached = read_json(state)
        if cached['identity_sha256'] != identity:
            raise ValueError('effect_identity_changed')
        if cached['status'] == 'complete':
            if sha256(folder / 'output.mp4') != cached['output_sha256']:
                raise ValueError('effect_output_changed')
            return cached
    started = time.time()
    record = {'status': 'processing', 'identity_sha256': identity,
              'source_sha256': sha256(source), 'parameters': parameters,
              'ffmpeg_version': version, 'started_at': started}
    atomic_json(state, record)
    temporary = folder / 'output.processing.mp4'
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-y', '-i', str(source),
               '-an', '-vf', parameters['filter'], '-c:v', parameters['encoder'],
               '-b:v', str(parameters['bitrate']), '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(temporary)]
    subprocess.run(command, check=True)
    facts = probe(temporary)
    temporary.replace(folder / 'output.mp4')
    record.update(status='complete', output_sha256=sha256(folder / 'output.mp4'),
                  output_probe=facts, completed_at=time.time(),
                  elapsed_seconds=time.time() - started)
    atomic_json(state, record)
    return record

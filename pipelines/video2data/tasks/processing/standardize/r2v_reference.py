"""把明确指定的普通视频整理成 MaaS 输入；裁剪位置和时间必须写入清单。

不改原文件，不推断新位姿。重复运行先验原文件与参数摘要，再复用参考片。
"""
import argparse
import json
import subprocess
from pathlib import Path
from video2data.common.storage.local import atomic_json, read_json, digest, sha256


def prepare(config_path, destination):
    config = read_json(config_path)
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    encoders = subprocess.check_output(['ffmpeg', '-hide_banner', '-encoders'], text=True, stderr=subprocess.DEVNULL)
    encoder = ['-c:v', 'libx264', '-crf', '18'] if 'libx264 ' in encoders else ['-c:v', 'h264_videotoolbox', '-b:v', '14M']
    rows = []
    for item in config['sources']:
        import re
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,79}', item['id']):
            raise ValueError('invalid_source_id')
        source = Path(item['path']).resolve()
        fingerprint = digest({'config': item, 'sha256': sha256(source), 'version': 'r2v-reference-1'})
        path = destination / (item['id'] + '.mp4')
        receipt = destination / (item['id'] + '.json')
        if receipt.exists():
            r = read_json(receipt)
            if r['identity_sha256'] != fingerprint or sha256(path) != r['reference_sha256']:
                raise ValueError('reference_changed_use_new_directory')
            rows.append(r)
            continue
        if path.exists():
            raise ValueError('orphan_reference_do_not_overwrite')
        duration = float(item.get('duration_s', 8))
        start = float(item.get('start_s', 0))
        if not 0 < duration <= 15 or start < 0:
            raise ValueError('reference_time_out_of_bounds')
        filters = []
        if item.get('crop_xywh'):
            x, y, w, h = map(int, item['crop_xywh'])
            if min(x, y) < 0 or min(w, h) <= 0:
                raise ValueError('invalid_crop')
            filters.append(f'crop={w}:{h}:{x}:{y}')
        filters.append('fps=24')
        args = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(source), '-ss', str(start),
                '-t', str(duration), '-vf', ','.join(filters), '-an', *encoder,
                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
        subprocess.run(args, check=True)
        r = {**item, 'path': str(source), 'source_sha256': sha256(source),
             'reference': str(path), 'reference_sha256': sha256(path), 'identity_sha256': fingerprint,
             'preparation_command': args, 'original_pose_labels_transferred': False}
        atomic_json(receipt, r); rows.append(r)
    atomic_json(destination / 'sources.json', rows)
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); print(json.dumps(prepare(a.config, a.output), ensure_ascii=False, indent=2))


def inspect_upload(folder, original_name):
    """最多60秒的普通素材，保留原文件；用实际解码位置记录截图帧号。"""
    import math
    import cv2
    folder=Path(folder);source=folder/'source.mp4';cap=cv2.VideoCapture(str(source))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps<=0 or n<3 or not 0.3<=n/fps<=60 or w*h>3840*2160:
            raise ValueError('请使用0.3—60秒、最高4K的可解码视频。')
        frames=[]
        for i,ratio in enumerate([0.2,0.5,0.8]):
            frame=round((n-1)*ratio);cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,img=cap.read()
            if not ok:raise ValueError('参考帧无法解码。')
            pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not cv2.imwrite(str(folder/f'frame_{i}.png'),img):raise ValueError('参考帧未保存。')
            frames.append({'frame':frame,'time_s':pts,'index':i})
        data={'name':Path(original_name).name[:160],'sha256':sha256(source),'width':w,'height':h,
              'fps':fps,'frames':frames,'duration_s':n/fps,'frame_count':n}
        atomic_json(folder/'upload.json',data);return data
    finally:cap.release()


def crop_reference(image_path, destination, box):
    """裁剪用户给定范围，不自动跟踪、不改背景，返回真实像素范围。"""
    import cv2
    im=cv2.imread(str(image_path))
    if im is None:raise ValueError('参考帧缺失。')
    h,w=im.shape[:2];xywh=[0,0,w,h]
    if box:
        x,y,bw,bh=box;x0,y0=int(x*w),int(y*h);x1,y1=min(w,round((x+bw)*w)),min(h,round((y+bh)*h))
        if x1-x0<8 or y1-y0<8:raise ValueError('参考框至少8像素，请框住完整飞机。')
        im=im[y0:y1,x0:x1];xywh=[x0,y0,x1-x0,y1-y0]
    if not cv2.imwrite(str(destination),im):raise ValueError('裁剪参考图未保存。')
    return xywh

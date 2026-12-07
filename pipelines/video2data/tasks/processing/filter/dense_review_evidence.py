"""Decode every source frame once, retaining native resolution and timestamps."""
import json
from pathlib import Path
import shutil
import subprocess

from video2data.common.storage.local import atomic_json, sha256
from .local_evidence import crop_lock, decode, box_pixels


def prepare(row, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with crop_lock(directory/'.decode.lock'):
        if shutil.disk_usage(directory).free < 12*1024**3:
            raise ValueError('disk_reserve_too_low')
        video = row['source_video']
        if sha256(video) != row['source_sha256']:
            raise ValueError('source_video_hash_mismatch')
        raw = subprocess.run(['ffprobe','-v','error','-select_streams','v:0',
            '-show_frames','-show_entries','frame=best_effort_timestamp_time',
            '-of','json',video],check=True,capture_output=True,text=True,timeout=60)
        pts = [float(f['best_effort_timestamp_time']) for f in json.loads(raw.stdout)['frames']]
        if len(pts) != row['source_frame_count'] or any(a >= b for a,b in zip(pts,pts[1:])):
            raise ValueError('native_frame_timeline_mismatch')
        if any(abs(pts[f['source_frame']]-f['pts_s'])>1e-4 for f in row['frames']):
            raise ValueError('sparse_and_native_pts_disagree')
        decoded = decode(video,pts,directory/'native')
        return [dict(source_frame=f['frame'],pts_s=f['pts'],path=f['path'],
                     sha256=f['sha256'],width=decoded['width'],height=decoded['height'],
                     view='full') for f in decoded['frames']]


def fixed_crops(frames, findings, directory):
    """Use a fixed union of object and reference boxes; never center per frame."""
    import cv2
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    boxes=[f[k] for f in findings for k in ('region_bbox','reference_bbox') if len(f.get(k,[]))==4]
    if not boxes:return []
    x0,y0,x1,y1=min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)
    w,h=frames[0]['width'],frames[0]['height']
    x0,y0,x1,y1=box_pixels([max(0,x0-40),max(0,y0-40),min(1000,x1+40),min(1000,y1+40)],w,h)
    if not 0 < (x1-x0)*(y1-y0)/(w*h) < .85:return []
    anchors=sorted({n for f in findings for n in f.get('evidence_frames',[]) if 0<=n<len(frames)})
    if not anchors:return []
    start,end=max(0,anchors[0]-4),min(len(frames)-1,anchors[-1]+4)
    selected=sorted({round(start+(end-start)*i/7) for i in range(8)})
    out=[]
    for n in selected:
        img=cv2.imread(frames[n]['path'])[y0:y1,x0:x1]
        scale=min(2.,832/max(img.shape[:2]))
        img=cv2.resize(img,(max(1,round(img.shape[1]*scale)),max(1,round(img.shape[0]*scale))))
        path=directory/f'{n:04d}.jpg'
        if not cv2.imwrite(str(path),img,[cv2.IMWRITE_JPEG_QUALITY,95]):raise OSError('crop_write_failed')
        out.append(dict(source_frame=n,pts_s=frames[n]['pts_s'],path=str(path.resolve()),
                        sha256=sha256(path),width=img.shape[1],height=img.shape[0],
                        view='fixed_crop',source_box=[x0,y0,x1,y1]))
    return out

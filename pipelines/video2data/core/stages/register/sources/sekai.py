"""Sekai 官方游戏航拍视频的小批接入；保留原 MP4，不用图片拼视频。

通过 ZIP 目录和 HTTP Range 只读取选定视频/相机文件，不下载 8.9 GB 整包。
固定上游 commit；原 Caption、相机 NPZ 与选择理由随视频登记。
来源相机文件先原样保留，本次处理使用 Pi3X，不能把估计值叫做游戏真值。
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import random
import threading
import zipfile
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from video2data.core.shared.storage.local import atomic_bytes,atomic_json,sha256

REVISION='3cf08273b01fa2f6c7019f523c9383caf0583ffc'
BASE=f'https://huggingface.co/datasets/Lixsp11/Sekai/resolve/{REVISION}/'
ARCHIVE=BASE+'sekai-game-drone.zip'
LICENSE='https://github.com/Lixsp11/sekai-codebase/blob/main/LICENSE'

class Budget:
    def __init__(self,limit):self.limit=limit;self.used=0;self.lock=threading.Lock()
    def reserve(self,count):
        with self.lock:
            if count<0 or self.used+count>self.limit:raise ValueError('sekai_download_budget_exceeded')
            self.used+=count

class RangeFile(io.RawIOBase):
    """只接受精确的部分响应；服务端忽略 Range 时立即停，不读整包。"""
    def __init__(self,budget):
        self.pos=0;self.budget=budget;self.session=requests.Session()
        self.session.mount('https://',HTTPAdapter(max_retries=Retry(total=2,backoff_factor=.5,status_forcelist=[429,502,503,504])))
        self.size=None;self._get(0,0)
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        if pos<0:raise ValueError('negative_zip_position')
        self.pos=pos;return pos
    def _get(self,start,end):
        expected=end-start+1;self.budget.reserve(expected)
        with self.session.get(ARCHIVE+f'?range={start}-{end}',headers={'Range':f'bytes={start}-{end}'},timeout=90,stream=True) as response:
            cr=response.headers.get('Content-Range','')
            if response.status_code!=206 or not cr.startswith(f'bytes {start}-{end}/'):
                raise ValueError('sekai_range_rejected_'+str(response.status_code))
            size=int(cr.split('/')[-1])
            if self.size is not None and size!=self.size:raise ValueError('sekai_archive_changed')
            self.size=size;data=bytearray()
            for chunk in response.iter_content(65536):
                data.extend(chunk)
                if len(data)>expected:raise ValueError('sekai_range_overflow')
            if len(data)!=expected:raise ValueError('sekai_range_truncated')
            return bytes(data)
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if n<=0:return b''
        if n>160*1024**2:raise ValueError('sekai_single_read_too_large')
        data=self._get(self.pos,self.pos+n-1);self.pos+=n;return data
    def close(self):self.session.close();super().close()


def select_clips(entries,annotations,count):
    """先覆盖不同来源录像，再轮流增加片段；不把相邻切片算成不同航次。"""
    names={x.filename for x in entries};groups=defaultdict(list)
    for name in sorted(names):
        p=Path(name)
        if p.suffix!='.mp4' or p.name not in annotations:continue
        camera='sekai-game-drone/'+annotations[p.name]['cameraFile']
        if camera not in names:continue
        groups[p.stem.split('_')[0]].append(name)
    rng=random.Random(42)
    for group in groups.values():rng.shuffle(group)
    chosen=[]
    for i in range(max(map(len,groups.values()),default=0)):
        for key in sorted(groups):
            if i<len(groups[key]):chosen.append(groups[key][i])
            if len(chosen)==count:return chosen
    raise ValueError('sekai_insufficient_matching_clips')


def fetch_member(z,name,root):
    path=Path(name)
    if path.is_absolute() or '..' in path.parts or '\\' in name:raise ValueError('unsafe_sekai_member')
    item=z.getinfo(name)
    if item.is_dir() or item.file_size>160*1024**2 or item.compress_size>160*1024**2:
        raise ValueError('sekai_member_size_invalid')
    dest=root/path
    if dest.is_symlink() or not dest.resolve().is_relative_to(root.resolve()):raise ValueError('unsafe_sekai_destination')
    # zipfile checks the stored CRC. Reuse only bytes that still match this pinned member.
    import zlib
    if dest.exists():
        raw=dest.read_bytes()
        if len(raw)!=item.file_size or zlib.crc32(raw)&0xffffffff!=item.CRC:raise ValueError('changed_sekai_download')
    else:
        raw=z.read(item);atomic_bytes(dest,raw)
    return dict(path=str(dest),sha256=sha256(dest),bytes=item.file_size,crc32=item.CRC,
                origin_uri=ARCHIVE+'#member='+name,archive_member=name,source_version=REVISION)


def prepare(args):
    from .sample_sets import source
    root=args.root;root.mkdir(parents=True,exist_ok=True);budget=Budget(2*1024**3)
    annotation_bytes=bytearray()
    with requests.get(BASE+'train/sekai-game-drone.csv',timeout=60,stream=True) as response:
        response.raise_for_status()
        for chunk in response.iter_content(65536):
            budget.reserve(len(chunk));annotation_bytes.extend(chunk)
            if len(annotation_bytes)>8*1024**2:raise ValueError('sekai_annotations_too_large')
    atomic_bytes(root/'original_annotations.csv',bytes(annotation_bytes))
    annotations={x['videoFile']:x for x in csv.DictReader(io.StringIO(annotation_bytes.decode('utf-8-sig')))}
    with RangeFile(budget) as remote,zipfile.ZipFile(remote) as z:
        chosen=select_clips(z.infolist(),annotations,args.count)
        atomic_json(root/'selection.json',dict(source_revision=REVISION,archive_url=ARCHIVE,archive_bytes=remote.size,
                    member_names=chosen,selection_seed=42,whole_archive_downloaded=False))
    def fetch(name):
        annotation=annotations[Path(name).name]
        with RangeFile(budget) as remote,zipfile.ZipFile(remote) as z:
            v=fetch_member(z,name,root/'raw');pose=fetch_member(z,'sekai-game-drone/'+annotation['cameraFile'],root/'raw')
        meta=root/'metadata'/(Path(name).stem+'.json');atomic_json(meta,annotation)
        return source(Path(v['path']),'sekai_game_drone',v['origin_uri'],[
            dict(path=pose['path'],sha256=pose['sha256'],role='source_camera_npz'),
            dict(path=str(meta),sha256=sha256(meta),role='source_annotation')],
            source_kind='original_video',source_version=REVISION,source_episode=Path(name).stem.split('_')[0],
            source_clip_id=Path(name).stem,domain='game_simulation',reference_caption=annotation['caption'],
            source_location_label=annotation.get('location'),source_camera_status='retained_not_imported_pi3x_used',
            license='noncommercial_research_only',license_reference=LICENSE,training_eligible=False)
    with ThreadPoolExecutor(max_workers=min(args.download_workers,3)) as pool:
        result=[]
        for item in pool.map(fetch,chosen):
            result.append(item)
            atomic_json(root/'download_progress.json',dict(inputs=result,requested=args.count,reserved_network_bytes=budget.used))
            print(json.dumps(dict(dataset='Sekai-Game-Drone',downloaded=len(result),requested=args.count)),flush=True)
    return result

"""固定区域放大与局部平面运动证据；不是三维真值或自动异常判决。

所有坐标均来自模型定位，未经人工修正。原画面保留；裁剪框在整条视频
固定，不跟着物体重新居中。只有可靠的局部同平面参照才计算补偿残差。
"""
import math
from pathlib import Path
import subprocess
from contextlib import contextmanager
import fcntl
import cv2
import numpy as np
from video2data.common.storage.local import atomic_json, read_json, sha256
from video2data.common.storage.local import locked,digest


@contextmanager
def crop_lock(path):
    """同一窗口的B/C/D等待同一份裁剪完成；批次总锁仍然使用非阻塞锁。"""
    with Path(path).open('a+b') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)


def box_pixels(box,width,height):
    x0,y0,x1,y1=box
    return [max(0,int(x0*width/1000)),max(0,int(y0*height/1000)),
            min(width,math.ceil(x1*width/1000)),min(height,math.ceil(y1*height/1000))]


def fixed_regions(objects,width,height):
    regions=[]
    for ob in objects:
        boxes=[o[k] for o in ob['observations'] for k in ['bbox','reference_bbox'] if len(o[k])==4]
        if not boxes:continue
        x0=min(b[0] for b in boxes);y0=min(b[1] for b in boxes)
        x1=max(b[2] for b in boxes);y1=max(b[3] for b in boxes)
        dx=(x1-x0)*.15;dy=(y1-y0)*.15
        coords=box_pixels([max(0,x0-dx),max(0,y0-dy),min(1000,x1+dx),min(1000,y1+dy)],width,height)
        regions.append(dict(object_id=ob['id'],name=ob['name'],box=coords,frame_policy='fixed_source_coordinates',
                            area_fraction=(coords[2]-coords[0])*(coords[3]-coords[1])/(width*height)))
    return regions


def decode(source,pts,folder):
    cv2.setNumThreads(1);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    cached=folder/'manifest.json'
    if cached.exists():
        data=read_json(cached)
        if data['source_sha256']!=sha256(source):raise ValueError('source_changed')
        if all(Path(e['path']).exists() and sha256(e['path'])==e['sha256'] for e in data['frames']):return data
        raise ValueError('decoded_frame_damaged')
    cap=cv2.VideoCapture(str(source));frames=[]
    for i,t in enumerate(pts):
        ok,img=cap.read()
        if not ok:raise ValueError('decode_incomplete')
        h,w=img.shape[:2];p=folder/f'{i:04d}.jpg'
        cv2.imwrite(str(p),img,[cv2.IMWRITE_JPEG_QUALITY,95])
        frames.append(dict(frame=i,pts=t,path=str(p.resolve()),sha256=sha256(p)))
    extra,_=cap.read();cap.release()
    if extra:raise ValueError('decode_count_mismatch')
    data=dict(source_sha256=sha256(source),width=w,height=h,frames=frames)
    atomic_json(cached,data);return data


def crops(decoded,localization,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    regions=fixed_regions(localization['objects'],decoded['width'],decoded['height']);out=[]
    for e in decoded['frames']:
        img=cv2.imread(e['path']);tiles=[]
        for r in regions:
            x0,y0,x1,y1=r['box'];tile=img[y0:y1,x0:x1]
            if tile.size==0:raise ValueError('empty_crop')
            # 统一高度后拼图；保留白色分隔线，避免被误认为同一连续场景。
            scale=320/tile.shape[0];tile=cv2.resize(tile,(max(1,round(tile.shape[1]*scale)),320))
            tiles.extend([tile,np.full((320,8,3),255,np.uint8)])
        if tiles:
            p=folder/f'{e["frame"]:04d}.jpg';cv2.imwrite(str(p),np.concatenate(tiles,axis=1),[cv2.IMWRITE_JPEG_QUALITY,95])
            out.append(dict(frame=e['frame'],pts=e['pts'],path=str(p.resolve()),sha256=sha256(p),regions=regions))
    data=dict(regions=regions,frames=out,execution='succeeded' if regions else 'blocked',
              reason=None if regions else 'automatic_localization_has_no_objects')
    atomic_json(folder/'manifest.json',data);return data


def window_crops(decoded,localization,evidence,folder):
    """每个推理窗口固定一次区域，逐对象独立送图，避免拼图缩小细节。

    取窗口内定位锚点及两端相邻锚点的并集，包含周围参照；不逐帧居中。
    锚点之间的可见性无法保证，保留原图供模型检查出框/遮挡。
    """
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    signature=digest(dict(objects=localization,frames=[(e['frame'],e['sha256']) for e in evidence]))
    with crop_lock(folder/'.lock'):
        p=folder/'manifest.json'
        if p.exists():
            value=read_json(p)
            if value['signature']!=signature:raise ValueError('window_crop_inputs_changed')
            if any(sha256(e['path'])!=e['sha256'] for e in value['frames']):raise ValueError('window_crop_damaged')
            return value
        first=min(e['frame'] for e in evidence);last=max(e['frame'] for e in evidence);objects=[]
        for o in localization['objects']:
            anchors=sorted(o['observations'],key=lambda v:v['frame'])
            inside=[x for x in anchors if first<=x['frame']<=last]
            before=[x for x in anchors if x['frame']<first];after=[x for x in anchors if x['frame']>last]
            # 邻近锚点仅界定范围，不宣称物体在未见帧存在。
            selected=([before[-1]] if before else [])+inside+([after[0]] if after else [])
            if selected:objects.append({**o,'observations':selected})
        regions=fixed_regions(objects,decoded['width'],decoded['height']);frames=[]
        for e in evidence:
            im=cv2.imread(decoded['frames'][e['frame']]['path'])
            for i,r in enumerate(regions):
                x0,y0,x1,y1=r['box'];tile=im[y0:y1,x0:x1]
                scale=832/max(tile.shape[:2]);tile=cv2.resize(tile,(max(1,round(tile.shape[1]*scale)),max(1,round(tile.shape[0]*scale))))
                out=folder/f'{e["frame"]:04d}_{i}.jpg';cv2.imwrite(str(out),tile,[cv2.IMWRITE_JPEG_QUALITY,95])
                frames.append(dict(frame=e['frame'],pts=e['pts'],path=str(out.resolve()),sha256=sha256(out),object_id=r['object_id'],object_name=r['name'],box=r['box']))
        value=dict(signature=signature,regions=regions,frames=frames,frame_range=[first,last],input_policy='separate_object_images_fixed_per_window')
        atomic_json(p,value);return value


def track(decoded,localization,folder):
    cv2.setNumThreads(1);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    images=[cv2.imread(e['path']) for e in decoded['frames']];grays=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in images]
    h,w=images[0].shape[:2];reports=[];overlay=[im.copy() for im in images]
    for ob in localization['objects']:
        anchors=sorted(ob['observations'],key=lambda o:o['frame'])
        anchor=next((o for o in anchors if o['coplanar'] and o['contacts'] and len(o['reference_bbox'])==4),None)
        if anchor is None:
            reports.append(dict(object_id=ob['id'],name=ob['name'],valid=False,reason='no_visible_same_plane_contact_reference',frames=[]));continue
        start=anchor['frame'];mask=np.zeros((h,w),np.uint8)
        x0,y0,x1,y1=box_pixels(anchor['reference_bbox'],w,h);mask[y0:y1,x0:x1]=255
        a,b,c,d=box_pixels(anchor['bbox'],w,h);mask[b:d,a:c]=0
        refs=cv2.goodFeaturesToTrack(grays[start],maxCorners=120,qualityLevel=.01,minDistance=6,mask=mask)
        if refs is None or len(refs)<8:
            reports.append(dict(object_id=ob['id'],name=ob['name'],valid=False,reason='insufficient_reference_features',frames=[]));continue
        contacts=np.array([[x*w/1000,y*h/1000] for x,y in anchor['contacts']],np.float32).reshape(-1,1,2)
        initial=np.concatenate([refs,contacts]);points=initial.copy();alive=np.ones(len(points),bool);nref=len(refs);records=[]
        for frame in range(start,len(images)):
            if frame>start:
                nxt,ok,_=cv2.calcOpticalFlowPyrLK(grays[frame-1],grays[frame],points,None,winSize=(21,21),maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
                if nxt is None:break
                back,back_ok,_=cv2.calcOpticalFlowPyrLK(grays[frame],grays[frame-1],nxt,None,winSize=(21,21),maxLevel=3)
                if back is None:break
                fb=np.linalg.norm(back-points,axis=2).ravel()
                alive &= ok.ravel().astype(bool)&back_ok.ravel().astype(bool)&(fb<1.5)&np.isfinite(nxt).all(axis=(1,2))
                alive &= (nxt[:,0,0]>=0)&(nxt[:,0,0]<w)&(nxt[:,0,1]>=0)&(nxt[:,0,1]<h)
                points=nxt
            ri=np.where(alive[:nref])[0];ci=np.where(alive[nref:])[0]+nref
            rec=dict(frame=frame,pts=decoded['frames'][frame]['pts'],valid=False,reference_points=len(ri),contact_points=len(ci))
            if len(ri)>=8 and len(ci):
                H,inliers=cv2.findHomography(initial[ri],points[ri],cv2.RANSAC,2.)
                if H is not None and inliers is not None:
                    predicted=cv2.perspectiveTransform(initial[ri],H)
                    error=np.linalg.norm(predicted-points[ri],axis=2).ravel();ratio=float(inliers.mean())
                    selected=error[inliers.ravel().astype(bool)]
                    med=float(np.median(selected)) if len(selected) else None
                    valid=ratio>=.7 and med is not None and math.isfinite(med) and med<=1.5 and np.isfinite(H).all() and np.linalg.cond(H)<1e7
                    rec.update(inlier_ratio=ratio,median_reference_error_px=med,valid=bool(valid))
                    if valid:
                        expected=cv2.perspectiveTransform(initial[ci],H);residual=np.linalg.norm(points[ci]-expected,axis=2).ravel()
                        rec.update(contact_residual_px=float(np.median(residual)),contact_points_xy=points[ci,0,:].tolist(),expected_contact_xy=expected[:,0,:].tolist())
                        for real,pred in zip(points[ci,0,:],expected[:,0,:]):
                            cv2.circle(overlay[frame],tuple(np.rint(real).astype(int)),5,(255,120,20),2)
                            cv2.line(overlay[frame],tuple(np.rint(real).astype(int)),tuple(np.rint(pred).astype(int)),(255,120,20),2)
            for point in points[ri,0,:]:cv2.circle(overlay[frame],tuple(np.rint(point).astype(int)),2,(50,200,100),-1)
            records.append(rec)
        valid=[r for r in records if r['valid']]
        reports.append(dict(object_id=ob['id'],name=ob['name'],plane=anchor['plane'],anchor_frame=start,
            assumption='模型认为接触点和参照同平面，未经三维标定；仅作复核证据',
            valid=len(valid)>=3,valid_fraction=len(valid)/max(1,len(records)),
            max_contact_residual_px=max((r['contact_residual_px'] for r in valid),default=None),frames=records))
    # 浏览器预览用H264，原始PTS另存；预览时长不用于算物理速度。
    fps=1/float(np.median(np.diff([e['pts'] for e in decoded['frames']])))
    raw=folder/'overlay.tmp.mp4';writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():raise ValueError('overlay_video_writer_unavailable')
    for i,im in enumerate(overlay):
        cv2.putText(im,f"frame {i} / {decoded['frames'][i]['pts']:.3f}s",(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2);writer.write(im)
    writer.release();out=folder/'tracking.mp4'
    encoders=subprocess.run(['ffmpeg','-hide_banner','-encoders'],check=True,capture_output=True,text=True).stdout
    encoder='libx264' if 'libx264' in encoders else 'h264_videotoolbox'
    quality=['-crf','22'] if encoder=='libx264' else ['-b:v','4M']
    subprocess.run(['ffmpeg','-v','error','-threads','2','-i',str(raw),'-c:v',encoder,'-threads','2',*quality,'-pix_fmt','yuv420p','-movflags','+faststart','-y',str(out)],check=True,capture_output=True)
    raw.unlink()
    result=dict(execution='succeeded',objects=reports,valid=any(o['valid'] for o in reports),
                physical_verdict=None,algorithm='Shi-Tomasi + pyramidal LK + forward/backward check + local-plane RANSAC',
                video=dict(path=str(out.resolve()),sha256=sha256(out),encoder=encoder),note='蓝色为接触点与平面预测的差，绿色为参照点；差异不是异常真值')
    atomic_json(folder/'manifest.json',result);return result


def track_summary(tracking,evidence):
    ids={e['frame'] for e in evidence};result=[]
    for o in tracking['objects']:
        valid=[r for r in o['frames'] if r['frame'] in ids and r['valid']]
        result.append(dict(object=o['name'],valid_frames=len(valid),input_frames=len(ids),
            max_residual_pixels=max((r['contact_residual_px'] for r in valid),default=None),
            measurements=[{k:r[k] for k in ['frame','pts','contact_residual_px']} for r in valid[::max(1,len(valid)//6)]],
            limitation=o.get('reason',o.get('assumption','不能判真值'))))
    return result

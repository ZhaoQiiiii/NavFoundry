"""连续原帧窗口：全时间轴覆盖，重叠只为避免变化落在窗口边界。

这不是正式视频切分，不生成新视频，不改变原 PTS。返回源帧索引供 VLM 检查。
"""
def windows(pts, window_seconds=2., overlap_seconds=.5, max_frames=48):
    if len(pts)<2 or any(b<=a for a,b in zip(pts,pts[1:])):
        raise ValueError('invalid_source_pts')
    if not 0<=overlap_seconds<window_seconds or max_frames<3:
        raise ValueError('invalid_temporal_window_config')
    out=[];start=0
    while start<len(pts):
        end=start
        while end+1<len(pts) and end-start+1<max_frames and pts[end+1]-pts[start]<window_seconds:
            end+=1
        out.append(list(range(start,end+1)))
        if end==len(pts)-1:break
        duration=pts[end+1]-pts[start]
        target=pts[start]+duration-min(overlap_seconds,duration/2)
        following=next((i for i in range(start+1,end+2) if pts[i]>=target),end+1)
        start=max(start+1,following)
    assert set(i for w in out for i in w)==set(range(len(pts)))
    return out

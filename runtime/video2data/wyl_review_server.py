"""Loopback-only read-only WYL paired-view review, isolated from old BEV demo."""
import argparse
from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import uuid

from video2data.common.storage.local import read_json, safe_child
from video2data.review_server import Handler as FileHandler

PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WYL 点云双视图 · 真实转换与来源追溯</title><style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#0c131b;color:#dfeaf4;font:15px/1.65 system-ui}main{max-width:1450px;margin:auto;padding:28px}
.top{display:flex;justify-content:space-between;align-items:center;gap:20px}.eyebrow{color:#66dbc5;font-size:12px;letter-spacing:2px}h1{font-size:28px;margin:6px 0}p{color:#9eafc2;margin:8px 0}a{color:#7bdaca}select,button{padding:9px;background:#172534;color:white;border:1px solid #354556;border-radius:7px}nav{display:flex;gap:20px;flex-wrap:wrap;padding:16px 0}.notice{border-left:3px solid #dca95e;background:#1b1c1d;padding:12px 16px;color:#dfcba9}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:20px}.card{background:#121d29;border:1px solid #2a3948;border-radius:12px;overflow:hidden}.title{padding:10px 16px;border-bottom:1px solid #293747;display:flex;justify-content:space-between}.title small{color:#7f96ac}.card img,.card video{display:block;width:100%;aspect-ratio:16/9;background:#05080d}.transport{background:#12202e;padding:15px;border-radius:10px;margin:16px 0}input{width:100%;accent-color:#6cdbc4}.pill{color:#6cdbc4}.details{display:grid;grid-template-columns:1fr 1fr;gap:16px}table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:10px 12px;text-align:left;border-bottom:1px solid #263646;word-break:break-all}th{width:155px;color:#9cacc0}pre{white-space:pre-wrap;word-break:break-all;padding:15px;font-size:12px;max-height:450px;overflow:auto}.footer{font-size:12px;color:#869aaf;margin-top:20px}@media(max-width:850px){.grid,.details{grid-template-columns:1fr}.top{display:block}main{padding:16px}}
</style><main><div class="top"><div><div class="eyebrow">WYL FAST-LIO · OPENLINEAGE</div><h1>点云双视图与来源追溯</h1><p>真实万远亮转换模块：后上方跟随视角 + 世界 XY 俯视图，不再使用旧统计投影。</p></div><select id="runs"></select></div>
<nav><a id="graph" target="_blank">血缘关系图 ↗</a><a id="run" target="_blank">本次 Run ↗</a><a id="manifest" target="_blank">产物清单</a><a id="mapping" target="_blank">逐帧来源</a><a id="verification" target="_blank">独立核验</a><a id="code" target="_blank">算子源码快照</a></nav>
<div class="notice">伪彩色点云投影，不是 RGB 视频。数值深度为虚拟相机到点的射线距离，单位尚未核实。40 帧历史窗口只用当前与过去点云；训练准入仍为否。</div><p id="status"></p>
<div class="grid"><div class="card"><div class="title">后上方跟随视角 <small>真实 render_rviz_sim</small></div><video id="video" controls muted></video><img id="liveRear" hidden></div><div class="card"><div class="title">俯视与轨迹 <small>真实 render_global_topdown</small></div><img id="top"></div></div>
<div class="transport"><label><input id="follow" type="checkbox" checked style="width:auto"> 跟随最新出图</label> · 输出帧 <span id="frameLabel" class="pill"></span> · <span id="playbackNote">处理中，图片随完成进度刷新</span> <input id="slider" type="range" min="0" value="0" step="1"></div>
<div class="details"><div class="card"><div class="title">这一帧来自哪里？</div><table id="details"></table></div><div class="card"><div class="title">当前帧 / 数值深度</div><img id="rear"><p style="padding:0 15px"><a id="depth" target="_blank">下载当前帧原生 NPZ 深度</a> · <a id="row" target="_blank">完整来源映射</a></p></div></div>
<div class="details" style="margin-top:16px"><div class="card"><div class="title">处理参数、算子与版本</div><pre id="geometry"></pre></div><div class="card"><div class="title">过去点云与 Odom 的贡献</div><pre id="contributions"></pre></div></div><p class="footer">H20 独立运行 · 原始文件只读 · 原始与派生产物分开 · 原数据坐标及外参未经训练验收</p></main>
<script>
const el=id=>document.getElementById(id),v=el('video'),s=el('slider');let active='',rows=[],meta={},mediaKey='',busy=false;
function hasSourceTimeline(){return rows.length&&typeof rows[0].playback_seconds==='number'}
function indexAtTime(time){if(!hasSourceTimeline())return Math.floor(time*10);let left=0,right=rows.length;while(left<right){let middle=(left+right)>>1;if(rows[middle].playback_seconds<=time)left=middle+1;else right=middle}return Math.max(0,left-1)}
function textTable(pairs){let body=el('details');body.replaceChildren();for(let [a,b]of pairs){let r=document.createElement('tr'),x=document.createElement('th'),y=document.createElement('td');x.textContent=a;y.textContent=String(b);r.append(x,y);body.append(r)}}
function show(index){if(!rows.length)return;let i=Math.max(0,Math.min(rows.length-1,index)),r=rows[i],base=meta.base_url;s.value=i;el('frameLabel').textContent=i+' / '+(rows.length-1);el('top').src=base+r.global_top;el('rear').src=base+r.over_shoulder;el('liveRear').src=base+r.over_shoulder;el('depth').href=base+r.depth;el('row').href='/review.json?run_id='+active;textTable([['Run ID',active],['源 Asset',r.source_asset_id],['源文件',meta.source_uri],['Topic',r.topic],['Topic 消息序号',r.source_message_index],['record_ns',r.record_ns],['header_ns',r.header_ns],['过去 Odom 序号',r.odom_source.message_index],['Odom 对齐差',r.alignment.delta_ns+' ns'],['贡献点云帧数',r.contributing_clouds.length],['渲染点数',r.render_points],['深度有效像素',r.statistics.nearest_depth_pixels],['代码摘要',meta.geometry.code_sha256]]);el('contributions').textContent=JSON.stringify({causal_window:r.causal_window,odom_source:r.odom_source,contributing_clouds:r.contributing_clouds,camera_position:r.camera_position,camera_intrinsics:r.camera_intrinsics_f_cx_cy,collision:r.collision},null,2)}
async function refresh(){
 if(!active||busy)return;
 if(meta.state?.run_id===active&&meta.state.publication_status==='passed'&&meta.state.lineage_status==='passed'&&meta.verification_available)return;
 busy=true;const requested=active;
 try{
  const response=await fetch('/review.json?run_id='+requested+'&after='+rows.length);if(!response.ok)throw Error('HTTP '+response.status);
  const data=await response.json();if(requested!==active)return;const previous=rows.length;
  if((data.rows_offset||0)===0)rows=data.rows;else if(data.rows_offset===rows.length)rows=rows.concat(data.rows);else throw Error('增量索引不连续');
  meta=data;meta.rows=rows;
  const done=meta.state.publication_status==='passed',base='/published/'+active+'/';
  el('graph').href='http://127.0.0.1:13000/lineage/job/'+meta.state.namespace+'/'+meta.state.job_name+'?depth=1';
  el('run').href='http://127.0.0.1:15000/api/v1/jobs/runs/'+active;
  for(const[id,path]of[['manifest','dataset_manifest.json'],['mapping','frame_mapping.jsonl'],['code','code_bundle.zip']]){el(id).removeAttribute('href');if(done)el(id).href=base+path}
  el('verification').removeAttribute('href');if(done)el('verification').href='/verification.json?run_id='+active;
  el('geometry').textContent=JSON.stringify(meta.geometry,null,2);
  el('status').textContent='处理 '+meta.state.processing_status+' · 阶段 '+meta.state.stage+' · 已出图 '+rows.length+'/'+(meta.state.requested_frames||rows.length)+' · 发布 '+meta.state.publication_status+' · 血缘 '+meta.state.lineage_status+' · 最近一帧 '+(meta.state.last_frame_seconds||0).toFixed(2)+' 秒 · 训练准入：否';
  el('playbackNote').textContent=!done?'处理中，图片随完成进度刷新':hasSourceTimeline()?'按 ROS 原始时间轴播放，未做帧间插值':'10 FPS 快放预览，不等于原始采集时长';
  s.max=Math.max(0,rows.length-1);v.style.display=done?'block':'none';el('liveRear').style.display=done?'none':'block';
  const nextKey=active+':'+done;if(nextKey!==mediaKey){mediaKey=nextKey;if(done)v.src=base+'over_shoulder.mp4';else{v.pause();v.removeAttribute('src')}}
  if(!rows.length){el('frameLabel').textContent='等待首帧（登记与 Odom 检查中）';return}
  show(!done&&el('follow').checked?rows.length-1:previous?Number(s.value):0);
 }catch(e){el('status').textContent='读取暂时失败，将自动重试：'+e.message}finally{busy=false}
}
async function catalog(initial=false){const response=await fetch('/catalog.json');const items=await response.json();const existing=new Set(Array.from(el('runs').options).map(o=>o.value));for(const item of items){if(existing.has(item.run_id))continue;let o=document.createElement('option');o.value=item.run_id;o.textContent=item.batch_id+' · '+item.run_id;el('runs').append(o)}if(initial&&items.length){const requested=new URLSearchParams(location.search).get('run_id');el('runs').value=items.some(x=>x.run_id===requested)?requested:items[0].run_id;active=el('runs').value;await refresh()}if(!items.length)el('status').textContent='尚无运行记录'}
s.oninput=()=>{el('follow').checked=false;if(meta.state?.publication_status==='passed')v.currentTime=(hasSourceTimeline()?rows[Number(s.value)].playback_seconds:Number(s.value)/10)+.001;show(Number(s.value))};v.ontimeupdate=()=>show(indexAtTime(v.currentTime));el('runs').onchange=()=>{active=el('runs').value;rows=[];mediaKey='';refresh()};catalog(true).catch(()=>el('status').textContent='读取失败，请检查隧道连接');setInterval(refresh,1000);setInterval(()=>catalog().catch(()=>{}),5000);
</script></html>'''


def ns_as_strings(value):
    if isinstance(value, list):
        return [ns_as_strings(x) for x in value]
    if isinstance(value, dict):
        return {k: str(v) if k.endswith("_ns") and isinstance(v, int) else ns_as_strings(v)
                for k, v in value.items()}
    return value


def review_data(root, run, after=0):
    work = root / "runs" / run
    published = root / "published" / run
    done = (published / "dataset_manifest.json").is_file()
    output = published if done else work / "publishing"
    state = read_json(work / "state.json")
    offset = 0
    if done:
        rows = [json.loads(line) for line in (output/"frame_mapping.jsonl").read_text().splitlines()]
        total = len(rows)
    else:
        index = read_json(work/"live_index.json") if (work/"live_index.json").exists() else {"rows": []}
        if "frame_count" in index:
            total = int(index["frame_count"])
            offset = min(after, total)
            rows = [read_json(work/"live_rows"/f"frame_{i:04d}.json") for i in range(offset, total)]
        else:
            total = len(index["rows"])
            offset = min(after, total)
            rows = index["rows"][offset:]
    assets = read_json(output/"asset_manifest.json")["assets"] if (output/"asset_manifest.json").exists() else []
    bag = next((a for a in assets if a["format"] == ".bag"), {})
    geometry = read_json(output/"geometry.json") if done else {
        "code_sha256": state["code_sha256"], "parameters": state["parameters"],
        "publication": "in_progress_not_a_frozen_dataset", "training_eligible": False}
    return {"rows": rows, "source_uri": bag.get("source_uri", "登记中"), "geometry": geometry,
            "state": state, "rows_offset": offset, "total_frames": total,
            "verification_available": (work/"reports"/"verification.json").is_file(),
            "base_url": ("/published/" if done else "/live/") + run + "/"}


class Handler(FileHandler):
    def do_GET(self):
        parsed = urlsplit(self.path)
        if parsed.path == "/":
            return self.payload(PAGE, "text/html")
        if parsed.path == "/catalog.json":
            states = sorted((self.root / "runs").glob("*/state.json"),
                            key=lambda p: p.parent.stat().st_mtime, reverse=True)
            return self.payload([{"run_id": s["run_id"], "batch_id": s["batch_id"]}
                                 for p in states for s in [read_json(p)]])
        if parsed.path.startswith("/live/"):
            try:
                from urllib.parse import unquote
                run, relative = unquote(parsed.path[len("/live/"):]).split("/", 1)
                run = str(uuid.UUID(run))
                work = self.root/"runs"/run
                compact = read_json(work/"live_index.json") if (work/"live_index.json").exists() else {}
                done = (self.root/"published"/run/"dataset_manifest.json").is_file()
                if "frame_count" in compact and not done:
                    import re
                    match = re.fullmatch(r"(?:over_shoulder|global_top|depth)/frame_(\d+)\.(?:png|npz)", relative)
                    if not match or int(match.group(1)) >= int(compact["frame_count"]):
                        raise ValueError("frame_not_committed")
                    row = read_json(work/"live_rows"/f"frame_{int(match.group(1)):04d}.json")
                    allowed = {row[k] for k in ("over_shoulder", "global_top", "depth")}
                else:
                    data = review_data(self.root, run)
                    allowed = {r[k] for r in data["rows"] for k in ("over_shoulder", "global_top", "depth")}
                if relative not in allowed:
                    raise ValueError("frame_not_committed")
                base = self.root / ("published" if done else "runs") / run
                if base.parent.name == "runs":
                    base = base / "publishing"
                path = safe_child(base, relative)
                body = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", self.guess_type(str(path)))
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                return self.wfile.write(body)
            except (OSError, ValueError, KeyError):
                return self.send_error(404)
        if parsed.path == "/review.json":
            try:
                run = str(uuid.UUID(parse_qs(parsed.query)["run_id"][0]))
                after = int(parse_qs(parsed.query).get("after", ["0"])[0])
                if after < 0:
                    raise ValueError("negative_offset")
                return self.payload(ns_as_strings(review_data(self.root, run, after)))
            except (OSError, ValueError, KeyError, StopIteration):
                return self.send_error(404)
        return super().do_GET()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()
    ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, root=args.root)).serve_forever()


if __name__ == "__main__":
    main()

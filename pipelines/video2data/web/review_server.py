"""Read-only, loopback-only review of published products and source mappings."""
import argparse
import json
import re
import shutil
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import uuid
from video2data.shared.storage.local import read_json, safe_child

PAGE = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>矿下数据血缘复现 · 检查产物</title><style>
body{max-width:1150px;margin:32px auto;padding:0 20px;font:16px/1.6 system-ui;color:#222;background:white}
h1{font-size:25px}label,select{font-size:16px}select{max-width:95%;padding:8px}.note{padding:12px;border:1px solid #ccc}
.views{display:flex;gap:18px;margin:20px 0}.views>div{flex:1}video,img{width:100%;background:#111;image-rendering:pixelated}
table{width:100%;border-collapse:collapse;table-layout:fixed}td,th{border:1px solid #ccc;padding:7px;text-align:left;word-break:break-all}th{width:180px}
input{width:100%}pre{white-space:pre-wrap;word-break:break-all}a{color:#1459b5}.muted{color:#555}
</style><h1>矿下点云处理与血缘核查</h1>
<p class="note">这里只展示 BEV 检查产物，不是训练数据。坐标、单位和因果性未确认；视频按 10 FPS 播放，不代表真实采集时间。</p>
<p><a id="marquez" href="http://127.0.0.1:13000/" target="_blank">Marquez 最新关系图</a> · <a id="runlineage" target="_blank">所选 Run 血缘记录</a> · <a id="manifest">数据清单</a> · <a id="mapping">逐帧映射</a> · <a id="verification">独立验证记录</a></p>
<p class="muted">Marquez 图显示作业的最新关系；查看历史运行时，以所选 Run 的输入、输出版本和独立验证记录为准。</p>
<label>运行记录 <select id="runs"></select></label><p id="status"></p>
<div class="views"><div>预览视频<video id="video" controls muted></video></div><div>当前帧<img id="frame"></div></div>
<label>输出帧 <span id="number"></span><input id="slider" type="range" min="0" value="0" step="1"></label>
<table id="details"></table><h2>参数与处理范围</h2><pre id="params"></pre>
<script>
let rows=[],meta={},active='',v=document.querySelector('#video'),slider=document.querySelector('#slider');
const el=id=>document.getElementById(id);
function table(values){const t=el('details');t.replaceChildren();for(const [name,value] of values){let tr=document.createElement('tr'),a=document.createElement('th'),b=document.createElement('td');a.textContent=name;b.textContent=String(value);tr.append(a,b);t.append(tr)}}
function show(i){if(!rows.length)return;i=Math.min(rows.length-1,Math.max(0,i));slider.value=i;el('number').textContent=i+' / '+(rows.length-1);el('frame').src='/published/'+active+'/frames/frame_'+String(i).padStart(4,'0')+'.png';let r=rows[i];table([['Run ID',active],['Episode ID',r.episode_id],['源 Asset ID',r.source_asset_id],['ROS Topic',r.topic],['Topic 内消息序号',r.source_message_index],['record 时间戳（纳秒）',r.record_ns],['header 时间戳（纳秒）',r.header_ns],['源文件',meta.source_uri],['坐标系',r.frame_id],['有效点数 / 范围内点数',r.finite_points+' / '+r.points_in_view],['代码摘要',meta.code_sha256]])}
async function select(){active=el('runs').value;const x=await(await fetch('/review.json?run_id='+active)).json();rows=x.rows;meta=x;el('marquez').href='http://127.0.0.1:13000/lineage/job/'+encodeURIComponent(x.state.namespace)+'/'+encodeURIComponent(x.state.job_name)+'?depth=1';el('runlineage').href='http://127.0.0.1:15000/api/v1/jobs/runs/'+active;el('manifest').href='/published/'+active+'/dataset_manifest.json';el('mapping').href='/published/'+active+'/frame_mapping.jsonl';el('verification').href='/verification.json?run_id='+active;el('status').textContent='处理：'+x.state.processing_status+'；发布：'+x.state.publication_status+'；血缘：'+x.state.lineage_status+'；训练准入：否';el('params').textContent=JSON.stringify(x.geometry,null,2);slider.max=rows.length-1;v.src='/published/'+active+'/preview.mp4';show(0)}
slider.oninput=()=>{v.currentTime=Number(slider.value)/10+0.001;show(Number(slider.value))};v.ontimeupdate=()=>show(Math.floor(v.currentTime*10));el('runs').onchange=select;
fetch('/catalog.json').then(r=>r.json()).then(items=>{for(const x of items){const o=document.createElement('option');o.value=x.run_id;o.textContent=x.batch_id+' · '+x.run_id;el('runs').append(o)}if(items.length)select();else el('status').textContent='还没有发布产物'}).catch(()=>el('status').textContent='读取失败，请检查服务');
</script></html>'''


class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,root,**kwargs):
        self.root=Path(root)
        super().__init__(*args,directory=str(self.root),**kwargs)

    def payload(self,data,mime="application/json"):
        payload=data.encode() if isinstance(data,str) else json.dumps(data,ensure_ascii=False).encode()
        self.send_response(200);self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(payload)));self.send_header("Cache-Control","no-store")
        self.end_headers();self.wfile.write(payload)

    def do_GET(self):
        parsed=urlsplit(self.path)
        try:
            if parsed.path=="/":return self.payload(PAGE,"text/html")
            if parsed.path=="/catalog.json":
                result=[]
                for p in sorted((self.root/"published").glob("*/dataset_manifest.json"),key=lambda p:p.stat().st_mtime,reverse=True):
                    report=read_json(p.parent/"run_report.json")
                    result.append({"run_id":report["run_id"],"batch_id":report["batch_id"]})
                return self.payload(result)
            if parsed.path in {"/review.json","/verification.json"}:
                run=str(uuid.UUID(parse_qs(parsed.query)["run_id"][0]))
                if parsed.path=="/verification.json":
                    return self.payload(read_json(self.root/"runs"/run/"reports"/"verification.json"))
                root=self.root/"published"/run
                rows=[json.loads(l) for l in (root/"frame_mapping.jsonl").read_text().splitlines()]
                for row in rows:
                    # JS Number cannot exactly represent ROS nanosecond epoch stamps.
                    for field in ("record_ns","header_ns"):row[field]=str(row[field])
                geom=read_json(root/"geometry.json")
                assets=read_json(root/"asset_manifest.json")["assets"]
                source=next(a for a in assets if a["asset_id"]==geom["source_asset_id"])
                return self.payload({"rows":rows,"geometry":geom,"code_sha256":geom["code_sha256"],
                    "source_uri":source["source_uri"],"state":read_json(self.root/"runs"/run/"state.json")})
            if parsed.path.startswith("/schemas/"):
                from urllib.parse import unquote
                p=safe_child(Path(__file__).resolve().parents[1]/"shared"/"schemas",unquote(parsed.path[len("/schemas/"):]))
                if p.suffix!=".json":raise ValueError()
                return self.payload(read_json(p))
            if parsed.path.startswith("/published/"):
                from urllib.parse import unquote
                p=safe_child(self.root,unquote(parsed.path.lstrip("/")))
                if not p.is_file():raise ValueError()
                return super().do_GET()
            self.send_error(404)
        except (ValueError,KeyError,OSError):self.send_error(404)

    def do_HEAD(self):
        if urlsplit(self.path).path.startswith("/published/"):
            return super().do_HEAD()
        self.send_error(405)

    def send_head(self):
        from urllib.parse import unquote
        parsed=urlsplit(self.path)
        if not parsed.path.startswith("/published/"):
            self.send_error(404);return None
        try:
            path=safe_child(self.root,unquote(parsed.path.lstrip("/")))
            if not path.is_file():raise ValueError()
            size=path.stat().st_size
            start,end,status=0,size-1,200
            value=self.headers.get("Range")
            if value:
                match=re.fullmatch(r"bytes=(\d*)-(\d*)",value)
                if not match or not any(match.groups()):raise ValueError()
                left,right=match.groups()
                if left:
                    start=int(left);end=min(int(right),size-1) if right else size-1
                else:
                    suffix=int(right)
                    if suffix<=0:raise ValueError()
                    start=max(0,size-suffix)
                if start>=size or end<start:
                    self.send_response(416);self.send_header("Content-Range",f"bytes */{size}")
                    self.send_header("Content-Length","0");self.end_headers();return None
                status=206
            stream=path.open("rb");stream.seek(start)
            self._remaining=end-start+1
            self.send_response(status)
            self.send_header("Content-Type",self.guess_type(str(path)))
            self.send_header("Accept-Ranges","bytes")
            self.send_header("Content-Length",str(self._remaining))
            if status==206:self.send_header("Content-Range",f"bytes {start}-{end}/{size}")
            self.end_headers()
            return stream
        except (OSError,ValueError):self.send_error(404);return None

    def copyfile(self,source,outputfile):
        remaining=self._remaining
        while remaining>0:
            block=source.read(min(1024*1024,remaining))
            if not block:break
            outputfile.write(block);remaining-=len(block)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",required=True)
    parser.add_argument("--port",type=int,default=8097)
    args=parser.parse_args()
    ThreadingHTTPServer(("127.0.0.1",args.port),partial(Handler,root=args.root)).serve_forever()


if __name__=="__main__":main()

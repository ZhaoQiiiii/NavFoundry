"""Loopback-only review UI with allowlisted immutable media and append-only reviews."""
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from video2data.shared.storage.local import read_json, safe_child
from video2data.core.stage_labels import LEGACY_STAGES
from .resources import asset_path, page_path
from video2data.core.publication import load_publication, trace, review, publish_revision


def curation_stage_labels(history, rows):
    """Display recorded order, not today's workflow as if old runs used it."""
    upstream = next((r.get("processing_origin", {}).get("stages", []) for r in rows
                     if r.get("processing_origin")), [])
    keys = list(dict.fromkeys(s["stage"] for s in upstream + history))
    labels = {k: LEGACY_STAGES[k] for k in keys if k in LEGACY_STAGES}
    names=sorted({r['model']['model'] for row in rows for r in row.get('caption',{}).get('results',[])})
    if names and 'caption' in labels:
        labels['caption']=('内容标注：'+' / '.join(names),'原视频抽帧、源描述及轨迹摘要','先独立描述，再比对参考；检查冲突和证据','模型响应、证据帧、筛选结论；不等于人工通过')
    if 'vipe' in labels:
        labels['vipe']=('时空对齐：ViPE 轨迹估计','原视频及连续推理范围','ViPE 反解相机运动，关联源帧和PTS','估计轨迹；内参缺失明确记录；非飞控真值')
    if not any("analysis" in r for r in rows):
        legacy = {
            "segments": ("历史批次：先切片", "PTS与镜头候选", "旧顺序先导出分析片段，再估计轨迹和标注", "历史片段及逐帧映射；未按新版重跑"),
            "vipe": ("历史批次：轨迹估计", "已切好的视频片段", "ViPE pose_only", "估计相机轨迹与内参"),
            "caption": ("历史批次：语义标注", "片段抽帧及参考指令", "先描述画面，再比较指令", "历史片段描述、结论及证据帧"),
            "qwen": ("历史批次：语义标注", "片段抽帧及参考指令", "先描述画面，再比较指令", "历史片段描述、结论及证据帧"),
        }
        labels.update({k: legacy[k] for k in labels if k in legacy})
    return labels


def handler(root, run_id):
    root=Path(root)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def reply(self,code,value):
            payload=json.dumps(value,ensure_ascii=False).encode()
            self.send_response(code);self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Content-Length",str(len(payload)));self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff");self.end_headers();self.wfile.write(payload)

        def send_file(self,path):
            size=path.stat().st_size;start=0;end=size-1
            header=self.headers.get("Range")
            if header:
                match=re.fullmatch(r"bytes=(\d+)-(\d*)",header)
                if not match:
                    self.reply(416,{"error":"invalid_range"});return
                start=int(match[1]);end=min(int(match[2]) if match[2] else end,end)
                if start>end:
                    self.reply(416,{"error":"invalid_range"});return
            self.send_response(206 if header else 200)
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if content_type.startswith("text/"):
                content_type += "; charset=utf-8"
            self.send_header("Content-Type",content_type)
            self.send_header("Content-Length",str(end-start+1));self.send_header("Accept-Ranges","bytes")
            self.send_header("X-Content-Type-Options","nosniff")
            if header:self.send_header("Content-Range",f"bytes {start}-{end}/{size}")
            if path.suffix==".html":
                ancestors = "'self' http://127.0.0.1:13000" if path.name == 'lineage.html' else "'none'"
                self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; media-src 'self'; frame-ancestors " + ancestors)
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start);remaining=end-start+1
                while remaining:
                    block=f.read(min(262144,remaining))
                    if not block:break
                    self.wfile.write(block);remaining-=len(block)

        def do_GET(self):
            try:
                url=urlsplit(self.path);q=parse_qs(url.query)
                asset = url.path.removeprefix("/")
                if "/" not in asset and asset.endswith((".js", ".css")):
                    try:
                        return self.send_file(asset_path(asset))
                    except FileNotFoundError:
                        return self.reply(404, {"error": "asset_not_found"})
                if url.path == '/manual':
                    return self.send_file(page_path('manual.html'))
                if url.path == '/results':
                    return self.send_file(page_path('results.html'))
                if url.path == '/api/stages':
                    import sys
                    from video2data.core.manual import status
                    result=status(root,run_id)
                    result['runtime_config']=str(root/'runs'/run_id/'config.json')
                    result['python']=sys.executable
                    result['working_directory']=str(Path(__file__).resolve().parents[4] / 'pipelines')
                    return self.reply(200,result)
                if url.path == '/api/stage-result':
                    from video2data.core.manual import result, stage_name
                    try:
                        stage_name(q['stage'][0])
                    except ValueError:
                        return self.reply(404, {'error':'unknown_stage'})
                    return self.reply(200,result(root,run_id,q['stage'][0],q.get('sample',[None])[0]))
                if url.path == '/api/stage-preview':
                    from video2data.core.manual import stage_name
                    from .manual_preview import preview
                    try:
                        stage_name(q['stage'][0])
                    except ValueError:
                        return self.reply(404, {'error':'unknown_stage'})
                    return self.reply(200,preview(root,run_id,q['stage'][0]))
                if url.path == '/stage-media':
                    from video2data.core.manual import stage_name
                    from .manual_preview import preview_file
                    try:
                        stage_name(q['stage'][0])
                    except ValueError:
                        return self.reply(404, {'error':'unknown_stage'})
                    return self.send_file(preview_file(root,run_id,q['stage'][0],q['path'][0]))
                version=q.get("version",[None])[0]
                active_folder,active_manifest,active_rows=load_publication(root,run_id,version)
                if url.path=="/":self.send_file(page_path("index.html"))
                elif url.path=="/overview":self.send_file(page_path("overview.html"))
                elif url.path=="/timing":self.send_file(page_path("timing.html"))
                elif url.path=="/lineage":self.send_file(page_path("lineage.html"))
                elif url.path=="/intermediates":self.send_file(page_path("intermediates.html"))
                elif url.path=="/api/benchmark-comparison":
                    comparison=root/'benchmark_comparison.json'
                    if comparison.exists():return self.reply(200,read_json(comparison))
                    return self.reply(404,{'error':'comparison_not_run'})
                elif url.path=="/api/catalog":
                    history=read_json(root/"runs"/run_id/"stage_history.json")
                    reviews=[read_json(p) for p in sorted((root/"reviews"/run_id).glob("*.json"))]
                    report=root/"runs"/run_id/"reports/verification.json"
                    versions=[read_json(p) for p in sorted((root/"runs"/run_id/"publications").glob("*.json"))]
                    verified=read_json(report) if report.exists() else None
                    if verified and verified.get("dataset_version")!=active_manifest["dataset_version"]:verified=None
                    stages=curation_stage_labels(history,active_rows)
                    from .recipes import operator_recipes
                    from video2data.shared.tasks.evaluation.dataset_statistics import benchmark_report
                    cfg=read_json(active_folder/'parameters.json')
                    recipes=operator_recipes(cfg)
                    benchmark=benchmark_report(root,run_id,active_folder,active_manifest,active_rows)
                    from .presentation import presentation
                    display=presentation(active_manifest, active_rows, history, benchmark, cfg,
                                         read_json(active_folder/'duplicates.json'))
                    self.reply(200,dict(manifest=active_manifest,rows=active_rows,history=history,stages=stages,reviews=reviews,versions=versions,
                        operator_recipes=recipes,benchmark=benchmark,presentation=display,
                        processing_order="align_annotate_segment_v2" if any("analysis" in r for r in active_rows) else "legacy_segment_first",
                        duplicates=read_json(active_folder/"duplicates.json"),verification=verified,
                        verification_note="上次验收快照，非实时服务健康状态"))
                elif url.path=="/api/trace":
                    self.reply(200,trace(root,run_id,q["sample"][0],int(q["frame"][0]),version))
                elif url.path=="/media":
                    relative=q["path"][0]
                    if relative not in {f["path"] for f in active_manifest["files"]}:raise ValueError("file_not_published")
                    self.send_file(safe_child(active_folder,relative))
                else:self.reply(404,{"error":"not_found"})
            except (BrokenPipeError,ConnectionResetError):pass
            except FileNotFoundError:self.reply(404,{"error":"stage_or_publication_not_available"})
            except (ValueError,KeyError,StopIteration,IndexError):self.reply(400,{"error":"invalid_request"})

        def do_POST(self):
            try:
                # Only the same-origin page can append a review; no cookies or public admin port.
                origin=urlsplit(self.headers.get("Origin",""))
                if self.path not in {"/api/review","/api/publish"} or self.headers.get("X-Review-Request")!="1" or origin.netloc!=self.headers.get("Host") or origin.scheme!="http":
                    self.reply(403,{"error":"same_origin_required"});return
                size=int(self.headers.get("Content-Length","0"))
                if size<1 or size>16384:raise ValueError("invalid_body")
                data=json.loads(self.rfile.read(size))
                result=publish_revision(root,run_id) if self.path=="/api/publish" else review(root,run_id,data["sample_id"],data["decision"],data["reviewer"],data.get("comment",""),data.get("caption"),version=data.get("version"))
                self.reply(201,result)
            except (ValueError,KeyError,TypeError):self.reply(400,{"error":"invalid_review"})

    return Handler


def serve(root,run_id,port):
    ThreadingHTTPServer(("127.0.0.1",port),handler(root,run_id)).serve_forever()

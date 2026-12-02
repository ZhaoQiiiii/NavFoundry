"""Loopback-only review UI with allowlisted immutable media and append-only reviews."""
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from common.storage.local import read_json, safe_child
from drone_pipeline.workflows.web_video_to_dataset.stages import STAGES
from .resources import asset_path, page_path
from drone_pipeline.publication import load_publication, trace, review, publish_revision


def generation_stage_labels(history):
    from drone_pipeline.nav_generation.pipeline import STAGES as GENERATION_STAGES
    labels=dict(GENERATION_STAGES)
    if any(x.get('stage')=='objects' and x.get('execution_mode')=='verified_result_import' for x in history):
        labels['objects']=['沿用物体筛选结果', '原批次固定候选与已完成的 Qwen 筛选',
            '核对输入、模型及结果哈希后导入；本批未重新调用筛选模型', '9 条已核验物体及原始筛选记录']
    return labels


def curation_stage_labels(history, rows):
    """Display recorded order, not today's workflow as if old runs used it."""
    upstream = next((r.get("processing_origin", {}).get("stages", []) for r in rows
                     if r.get("processing_origin")), [])
    keys = list(dict.fromkeys(s["stage"] for s in upstream + history))
    labels = {k: STAGES[k] for k in keys if k in STAGES}
    names=sorted({r['model']['model'] for row in rows for r in row.get('qwen',{}).get('results',[])})
    if names and 'qwen' in labels:
        labels['qwen']=('内容标注：'+' / '.join(names),'原视频抽帧、源描述及轨迹摘要','先独立描述，再比对参考；检查冲突和证据','模型响应、证据帧、筛选结论；不等于人工通过')
    backends=sorted({r.get('vipe',{}).get('backend','vipe') for r in rows if r.get('source',{}).get('kind')!='spatialvid'})
    if 'vipe' in labels and any(b!='vipe' for b in backends):
        name=' / '.join({'pi3':'Pi3','pi3x':'Pi3X','vipe':'ViPE'}[b] for b in backends)
        labels['vipe']=('时空对齐：'+name+' 轨迹估计','原视频及连续推理范围',name+' 反解相机运动，关联源帧和PTS','估计轨迹；内参缺失明确记录；非飞控真值')
    if not any("analysis" in r for r in rows):
        legacy = {
            "segments": ("历史批次：先切片", "PTS与镜头候选", "旧顺序先导出分析片段，再估计轨迹和标注", "历史片段及逐帧映射；未按新版重跑"),
            "vipe": ("历史批次：轨迹估计", "已切好的视频片段", "ViPE pose_only", "估计相机轨迹与内参"),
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
                if url.path == "/architecture":
                    return self.send_file(page_path("architecture.html"))
                if url.path == "/api/architecture":
                    from drone_pipeline.framework.architecture import architecture, code_tree
                    return self.reply(200, dict(architecture(), code_tree=code_tree()))
                if url.path == '/manual':
                    return self.send_file(page_path('manual.html'))
                if url.path == '/results':
                    return self.send_file(page_path('results.html'))
                if url.path == '/api/stages':
                    import sys
                    from drone_pipeline.workflows.web_video_to_dataset.manual import status
                    result=status(root,run_id)
                    result['runtime_config']=str(root/'runs'/run_id/'config.json')
                    result['python']=sys.executable
                    result['working_directory']=str(Path(__file__).resolve().parents[2] / 'runtime')
                    return self.reply(200,result)
                if url.path == '/api/stage-result':
                    from drone_pipeline.workflows.web_video_to_dataset.manual import result
                    return self.reply(200,result(root,run_id,q['stage'][0],q.get('sample',[None])[0]))
                if url.path == '/api/stage-preview':
                    from .manual_preview import preview
                    return self.reply(200,preview(root,run_id,q['stage'][0]))
                if url.path == '/stage-media':
                    from .manual_preview import preview_file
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
                    from drone_pipeline.tasks.evaluation.dataset_statistics import benchmark_report
                    cfg=read_json(active_folder/'parameters.json')
                    recipes=operator_recipes(cfg)
                    benchmark=benchmark_report(root,run_id,active_folder,active_manifest,active_rows)
                    from .presentation import presentation
                    display=presentation(active_manifest, active_rows, history, benchmark, cfg,
                                         read_json(active_folder/'duplicates.json'))
                    if all(r['source']['kind']=='spatialvid' for r in active_rows):
                        recipes[3]=dict(stage='对齐',operator='alignment.source_pose.import_source_pose',
                            algorithm='导入来源估计轨迹；本批未调用 ViPE / Pi3',
                            parameters={'mapping':'source frame index → original PTS','interpolation':False},
                            output='来源 c2w、内参与原帧映射；单位未标定，不是真实动作')
                    generation=None
                    origin=active_folder/'artifacts/generation_origin'
                    if (origin/'generation_manifest.json').exists():
                        generation_history=read_json(origin/'history.json')
                        generation=dict(manifest=read_json(origin/'generation_manifest.json'),
                            history=generation_history,stages=generation_stage_labels(generation_history))
                    self.reply(200,dict(manifest=active_manifest,rows=active_rows,history=history,stages=stages,reviews=reviews,versions=versions,
                        operator_recipes=recipes,benchmark=benchmark,presentation=display,
                        generation=generation,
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


def serve_generation(root,port):
    """The same review page shows honest pre-publication status, then real results."""
    root=Path(root)
    Base=handler(root/'curation','not-published')
    class Handler(Base):
        def active(self):
            rid=read_json(root/'latest_generation.json')['run_id']
            run=root/'generation/runs'/rid
            if (run/'curation.json').exists():
                cid=read_json(run/'curation.json')['run_id']
                try:
                    load_publication(root/'curation',cid)
                    return run,handler(root/'curation',cid)
                except (FileNotFoundError,ValueError,KeyError):pass
            return run,None

        def do_GET(self):
            run,ready=self.active()
            if ready:return ready.do_GET(self)
            route=urlsplit(self.path).path
            if route=='/':return self.send_file(page_path('index.html'))
            if route!='/api/catalog':return self.reply(404,{'error':'not_published'})
            work=run/'work'
            def lines(name):
                path=work/name
                return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
            history=[read_json(p) for p in sorted((run/'stages').glob('*.json'))]
            curation_history=[]
            if (run/'curation.json').exists():
                cid=read_json(run/'curation.json')['run_id']
                curation_run=root/'curation/runs'/cid
                curation_history=[read_json(p) for p in sorted((curation_run/'stages').glob('*.state.json'))]
            reason='生成和清洗尚未全部完成。此处展示实际阶段记录，不展示旧视频冒充本批结果。'
            log=run/'logs/tasks.log'
            if log.exists() and 'No eligible object for bypassing_objects/indoor' in log.read_text():
                reason='现有 24 个候选中，没有通过筛选的室内绕行物体；任务规划已停止，等待确认是否将左右绕行都放在户外。没有提交视频生成请求。'
            self.reply(200,dict(generation_only=True,run_id=run.name,stages=generation_stage_labels(history),history=history,
                blocked=any(x.get('execution')=='failed' for x in history+curation_history),
                curation_history=curation_history,curation_stages=STAGES,
                candidates=sum(1 for x in (run/'candidates.jsonl').read_text().splitlines() if x.strip()),
                accepted_objects=lines('objects.jsonl'),tasks=lines('tasks.jsonl'),prompts=lines('prompts.jsonl'),
                videos=lines('videos.jsonl'),reason=reason,training_eligible=False))

        def do_POST(self):
            _,ready=self.active()
            if ready:return ready.do_POST(self)
            self.reply(405,{'error':'no_review_publication'})
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()

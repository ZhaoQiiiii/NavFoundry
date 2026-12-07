"""只读实验页：支持浏览器按字节读取视频，保证证据时间跳转可用。"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import re
import json
from urllib.parse import urlsplit,parse_qs


def byte_range(value,size):
    match=re.fullmatch(r'bytes=(\d*)-(\d*)',value or '')
    if not match or size<=0 or not any(match.groups()):raise ValueError('invalid_range')
    a,b=match.groups()
    if not a:
        if int(b)<=0:raise ValueError('invalid_suffix')
        start=max(0,size-int(b));end=size-1
    else:start=int(a);end=min(int(b),size-1) if b else size-1
    if start>=size or start>end:raise ValueError('unsatisfied_range')
    return start,end


class Handler(SimpleHTTPRequestHandler):
    # 未配置 review_root 时保持旧的只读行为。仅本轮复核JSON允许写入，
    # 不提供任意路径、文件上传、模型调用或删除接口。
    def __init__(self,*args,review_root=None,**kwargs):
        self.review_root=Path(review_root).resolve() if review_root else None
        super().__init__(*args,**kwargs)

    def json_response(self,status,data):
        body=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)

    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/api/local-screening/lineage' and self.review_root:
            from video2data.common.storage.local import read_json
            from video2data.common.lineage.client import query_run
            run_id=parse_qs(urlsplit(self.path).query).get('run',[''])[0]
            events=[read_json(p) for p in (self.review_root/'outbox/sent').glob('*.json')]
            if run_id not in {e['run']['runId'] for e in events}:return self.json_response(404,dict(error='run_not_delivered'))
            try:return self.json_response(200,query_run(read_json(self.review_root/'input.json')['settings']['lineage_endpoint'],run_id))
            except Exception:return self.json_response(503,dict(error='lineage_temporarily_unavailable'))
        if path=='/api/local-screening' and self.review_root:
            from video2data.common.storage.local import read_json
            from video2data.tasks.evaluation.dataset_statistics.local_screening import labels,evaluate
            data=read_json(self.review_root/'index.json');reviews=labels(self.review_root)
            settings=read_json(self.review_root/'input.json').get('settings',{})
            # 只把可展示的推理配置送到页面，不返回鉴权、环境变量或整个端点配置。
            data['model_settings']={k:settings.get(k) for k in ['max_tokens','max_image_side']}
            data['model_settings']['model']=settings.get('model',{}).get('model')
            data['reviews']=reviews
            data['evaluation']={a:evaluate(data['rows'],reviews,a) for a in ['A','B','C','D']}
            data['review_count']=len(reviews)
            for name in ['controller','execution','verification','lineage_delivery','independent_audit']:
                p=self.review_root/(name+'.json');data[name]=read_json(p) if p.exists() else None
            events=[]
            for state in ['pending','sent']:
                for p in (self.review_root/'outbox'/state).glob('*.json'):
                    e=read_json(p)
                    if e.get('eventType')=='COMPLETE':events.append(dict(run_id=e['run']['runId'],job=e['job']['name'],inputs=e['inputs'],outputs=e['outputs'],delivery=state))
            data['lineage_events']=events
            self.json_response(200,data);return
        return super().do_GET()

    def translate_path(self,path):
        if urlsplit(path).path=='/api/local-screening/media' and self.review_root:
            from video2data.common.storage.local import read_json
            q=parse_qs(urlsplit(path).query);sid=q.get('sample',[''])[0];kind=q.get('kind',[''])[0]
            cfg=read_json(self.review_root/'input.json');row=next((r for r in cfg['rows'] if r['sample_id']==sid and r['cohort']!='remaining'),None)
            if row:
                if kind=='video':return row['source']['path']
                p=self.review_root/'samples'/sid/'evidence.json'
                if p.exists():
                    ev=read_json(p)
                    if kind=='tracking':return ev['tracking']['video']['path']
                    if kind in {'frame','crop'}:
                        try:i=int(q.get('frame',['-1'])[0])
                        except ValueError:i=-1
                        frames=ev['decoded' if kind=='frame' else 'crops']['frames']
                        if kind=='crop' and q.get('task'):
                            task=q['task'][0]
                            if not re.fullmatch(r'(same_frames_(presence|motion)|continuous_\d{3})',task):return str(self.review_root/'not-found')
                            cp=self.review_root/'samples'/sid/'window_crops'/task/'manifest.json'
                            if not cp.exists():return str(self.review_root/'not-found')
                            frames=read_json(cp)['frames']
                            if q.get('object'):frames=[e for e in frames if e.get('object_id')==q['object'][0]]
                        entry=next((e for e in frames if e['frame']==i),None)
                        if entry:return entry['path']
            return str(self.review_root/'not-found')
        return super().translate_path(path)

    def do_POST(self):
        if urlsplit(self.path).path!='/api/local-screening/review' or not self.review_root:
            return self.json_response(404,dict(error='not_found'))
        origin=self.headers.get('Origin')
        if origin and urlsplit(origin).netloc!=self.headers.get('Host'):
            return self.json_response(403,dict(error='same_origin_required'))
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=16384:raise ValueError('invalid_body_size')
            if not self.headers.get('Content-Type','').startswith('application/json'):raise ValueError('json_required')
            from video2data.tasks.evaluation.dataset_statistics.local_screening import save_review
            data=json.loads(self.rfile.read(length));saved=save_review(self.review_root,data)
            return self.json_response(200,saved)
        except (ValueError,TypeError,KeyError):return self.json_response(400,dict(error='复核未保存：请核对人员、结论、对象和时间。'))

    def send_head(self):
        self.remaining=None
        header=self.headers.get('Range');path=Path(self.translate_path(self.path))
        if not header or not path.is_file():return super().send_head()
        size=path.stat().st_size
        try:start,end=byte_range(header,size)
        except ValueError:
            self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.send_header('Content-Length','0');self.end_headers();return None
        stream=path.open('rb');stream.seek(start);self.remaining=end-start+1
        self.send_response(206);self.send_header('Content-Type',self.guess_type(str(path)))
        self.send_header('Content-Length',str(self.remaining));self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.send_header('Accept-Ranges','bytes');self.end_headers();return stream

    def copyfile(self,source,outputfile):
        try:
            if self.remaining is None:return super().copyfile(source,outputfile)
            while self.remaining:
                chunk=source.read(min(self.remaining,1024*1024))
                if not chunk:break
                outputfile.write(chunk);self.remaining-=len(chunk)
        except (BrokenPipeError,ConnectionResetError):pass


class ReviewHTTPServer(ThreadingHTTPServer):
    # 页面同时读取视频、参考帧和结果JSON；默认5个待接入连接容易在突发加载时被拒绝。
    # 这里只增加本地静态服务的TCP等待队列，不改变模型请求并发或接口权限。
    request_queue_size = 128


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,required=True);p.add_argument('--review-root');a=p.parse_args()
    ReviewHTTPServer((a.host,a.port),partial(Handler,directory=str(Path(a.root).resolve()),review_root=a.review_root)).serve_forever()

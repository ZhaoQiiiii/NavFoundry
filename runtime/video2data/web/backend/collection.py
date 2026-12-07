"""多数据集只读入口：一个页面切换多个已经登记的批次。

dataset 查询参数决定读取哪个运行，不能用跨标签页共享 Cookie 混淆来源。
页面与媒体请求都保留 dataset；写请求一律拒绝，不从浏览页面启动计算。
算法在 tasks，批次运行在 workflows，本文件只负责路由。
"""
import argparse
import re
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs,urlsplit
from video2data.common.storage.local import read_json,safe_child,sha256
from .resources import page_path
from .server import handler
from video2data.tasks.evaluation.dataset_statistics.batch_report import summarize
from .specialists import dispatch as specialists_dispatch
from .annotation_comparison import dispatch as comparison_dispatch

DATASET_NAMES={'sekai_game':'Sekai 游戏航拍视频','showcase':'讲解样例','spatialvid':'SpatialVID 实景视频','internal':'内部生成视频','tartanair':'TartanAir 仿真序列','auair':'AU-AIR 航拍序列'}


def attach_reported_cases(value, path):
    """把看片反馈并排展示；只匹配同一原片，不改模型分类或人工统计。

    反馈可能来自一次讨论，不能自动升级成人工真值。它存放在独立文件中，
    不回写已冻结的筛选清单；哈希不同的同名视频也不能套用旧意见。
    """
    rows={r['sample_id']:r for r in value.get('rows',[])}
    value['reported_cases']=[]
    if not path or not Path(path).is_file():return value
    for note in read_json(path).get('cases',[]):
        row=rows.get(note.get('sample_id'))
        if not row or row['source_sha256']!=note.get('source_sha256'):continue
        row['reported_issue']=note
        value['reported_cases'].append(note)
    return value


def selected_job(jobs,name,version=None,history=()):
    """主入口指向新版本；带旧 version 的链接仍能读回原发布目录。"""
    job=next((j for j in jobs if j['name']==name),None)
    if version and re.fullmatch(r'review_[0-9a-f]{32}',version):
        for candidate in [*jobs,*history]:
            if candidate['name'] in {name,name+'_legacy'} and (Path(candidate['root'])/'published'/version).is_dir():
                return candidate
    return job


def serve(plan,port,hidden_datasets=()):
    base=Path(read_json(plan)['root'])
    jobs=read_json(base/'jobs.json')['jobs']
    first=jobs[0]
    class Handler(handler(first['root'],first['run_id'])):
        def send_file(self,path):
            if path.suffix!='.html':return super().send_file(path)
            # Propagate dataset selection through legacy read-only pages and media
            # requests; selection is URL-scoped, never a cross-tab cookie.
            bootstrap="""<script>(function(){const ds=new URLSearchParams(location.search).get('dataset');if(!ds)return;const original=window.fetch;window.fetch=function(input,init){if(typeof input==='string'){const u=new URL(input,location.href);if(u.origin===location.origin){u.searchParams.set('dataset',ds);input=u.pathname+u.search}}return original.call(this,input,init)};document.addEventListener('click',e=>{const a=e.target.closest('a[href]');if(!a)return;const u=new URL(a.href);if(u.origin===location.origin){u.searchParams.set('dataset',ds);a.href=u.href}},true)})();</script>"""
            body=(path.read_text() if path.name in {'physical_screening.html','specialists.html'} else path.read_text().replace('<script>',bootstrap+'<script>',1)).encode()
            self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            jobs=read_json(base/'jobs.json')['jobs'];query=parse_qs(urlsplit(self.path).query)
            route=urlsplit(self.path).path
            if comparison_dispatch(self, route, query, read_json(plan)):return
            if specialists_dispatch(self, route, query, read_json(plan)):return
            if route=='/screening':return self.send_file(page_path('physical_screening.html'))
            if route in {'/api/physical-screening','/screening-media','/screening-video'}:
                configured=read_json(plan).get('physical_screening_root')
                if not configured:return self.reply(404,{'error':'physical_screening_not_configured'})
                folder=Path(configured)
                if route=='/api/physical-screening':
                    index=folder/'index.json'
                    value=read_json(index) if index.exists() else {'rows':[],'finished':False}
                    # 用持久化的真实 Run 补充页面回查，不改已冻结的样本结果。
                    states={}
                    for name in {r['dataset'] for r in value['rows']}:
                        state=folder/'groups'/name/'state.json'
                        if state.exists():states[name]=read_json(state)
                    for row in value['rows']:
                        s=states.get(row['dataset'],{})
                        row['screening_lineage']={k:s.get(k) for k in ('run_id','namespace','job_name','input_dataset','code_sha256','parameters')}
                        row['screening_lineage']['complete']=(folder/'groups'/row['dataset']/'complete.json').exists()
                    attach_reported_cases(value,read_json(plan).get('physical_screening_feedback'))
                    return self.reply(200,value)
                if route=='/screening-video':
                    sample=query.get('sample',[''])[0]
                    row=next((r for r in read_json(folder/'index.json')['rows'] if r['sample_id']==sample),None)
                    if not row:return self.reply(404,{'error':'unknown_sample'})
                    path=Path(row['source_path'])
                    if not path.is_file() or sha256(path)!=row['source_sha256']:return self.reply(409,{'error':'source_video_changed'})
                    return self.send_file(path)
                try:
                    path=safe_child(folder/'samples',query.get('path',[''])[0])
                    if path.suffix not in {'.jpg','.json'} or not path.is_file():raise ValueError('invalid_evidence_file')
                    return self.send_file(path)
                except (ValueError,KeyError):return self.reply(404,{'error':'evidence_not_found'})
            if urlsplit(self.path).path=='/api/collections':
                result=[]
                for j in jobs:
                    p=Path(j['root']);state=p/'batch_status.json';pub=p/'runs'/j['run_id']/'publication.json'
                    result.append(dict(name=j['name'],display_name=j.get('display_name') or DATASET_NAMES.get(j['name'],j['name']),input_count=j['input_count'],run_id=j['run_id'],
                        visible=j['name'] not in hidden_datasets,published=pub.exists(),status=read_json(state) if state.exists() else {'status':'not_started'}))
                return self.reply(200,dict(datasets=result,report=summarize(plan),hidden_datasets=list(hidden_datasets)))
            name=query.get('dataset',[jobs[0]['name']])[0]
            # 历史批次只用于旧版本回查，不计入本批数量和完成进度。
            history=read_json(plan).get('history_jobs',[])
            job=selected_job(jobs,name,query.get('version',[None])[0],history)
            if not job:return self.reply(404,{'error':'unknown_dataset'})
            return handler(job['root'],job['run_id']).do_GET(self)
        def do_POST(self):return self.reply(405,{'error':'read_only_collection'})
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--port',type=int,default=18139)
    p.add_argument('--hidden-datasets',default='',help='逗号分隔；从主展示隐藏，旧链接仍可回查')
    args=p.parse_args();serve(args.plan,args.port,set(filter(None,args.hidden_datasets.split(','))))


if __name__=='__main__':main()

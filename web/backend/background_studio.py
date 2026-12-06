"""视频换景操作页；默认本机，可显式配置同 WiFi 共享。

单队列串行调用共享账号。服务器重启后运行中任务改为可恢复，不自动重复提交。
"""
import argparse
import getpass
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit, unquote
from common.storage.local import atomic_json, read_json, locked
from drone_pipeline.configs.sections import load_task_settings
from web.backend.resources import page_path
from web.backend.static_server import Handler as RangeHandler
from drone_pipeline.workflows.generated_video_to_review.background_studio import options, inspect_upload, prepare, execute, validate_choices, prompt_for

ID = re.compile(r'^[a-f0-9]{32}$')

class QueueFull(ValueError):
    """队列忙时让页面提示稍后再试，不把它显示成参数错误。"""

class Studio:
    def __init__(self,root,public,service,public_url=None,max_pending=12,vlm=None):
        self.root=Path(root).resolve();self.public=Path(public).resolve();self.service=service;self.public_url=public_url
        for p in [self.root/'uploads',self.root/'jobs',self.public/'uploads',self.public/'runs']:p.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock();self.wake=threading.Event()
        self.max_pending=max_pending
        self.vlm=vlm
        # 多人上传时限制同时解码的数量，避免把服务电脑内存耗尽。
        self.upload_slots=threading.BoundedSemaphore(2)
        shutil.copy2(page_path('background_studio.html'),self.public/'index.html')
        # 若在冻结计划后、登记队列前断电，也把准备好的任务找回来。
        for p in (self.root/'jobs').glob('*/plan.json'):
            state=p.parent/'state.json'
            if not state.exists():
                plan=read_json(p)
                atomic_json(state,{'id':p.parent.name,'status':'interrupted','created_at':p.stat().st_mtime,
                    'title':plan['title'],'choices':plan['choices'],'message':'计划已保存，可恢复原任务。'})
        # 原执行PID已消失时，交给用户恢复；有服务任务号的只查询。
        for p in (self.root/'jobs').glob('*/state.json'):
            s=read_json(p)
            if s['status']=='running':s.update(status='interrupted',message='本机服务中断，可按原任务号恢复。');atomic_json(p,s)

    def job(self,i):
        if not ID.fullmatch(i):raise ValueError('任务编号无效。')
        return self.root/'jobs'/i

    def create(self,d):
        i=d.get('request_id','');root=self.job(i);u=d.get('upload_id','')
        if not ID.fullmatch(u):raise ValueError('请先上传视频。')
        with self.lock:
            state=root/'state.json'
            if state.exists():return read_json(state) # 浏览器重复提交同一请求不会多生成。
            pending=sum(read_json(p)['status'] in ('queued','running') for p in (self.root/'jobs').glob('*/state.json'))
            if pending>=self.max_pending:raise QueueFull('队列已满，请等待现有任务完成后再提交。')
            plan=prepare(root,self.root/'uploads'/u,d,self.service,self.vlm)
            s={'id':i,'status':'queued','created_at':time.time(),'title':plan['title'],
               'choices':plan['choices'],'source_name':plan['cases'][0]['source_label'],'message':'等待前一个任务结束后生成。'}
            atomic_json(state,s);self.wake.set();return s

    def resume(self,i):
        root=self.job(i)
        with self.lock:
            s=read_json(root/'state.json')
            if s['status'] in ['queued','running','returned']:return s
            records=[read_json(p) for p in (root/'cases').glob('*/record.json')]
            if any(r['status'] in ['failed','submission_unknown'] for r in records):
                raise ValueError('存在失败或提交状态不明的项，不能直接再次生成。请核查服务任务，已成功结果保留。')
            s.update(status='queued',message='恢复原任务，已返回结果不会重复生成。');atomic_json(root/'state.json',s);self.wake.set();return s

    def states(self):
        rows=[]
        for p in sorted((self.root/'jobs').glob('*/state.json'),key=lambda p:p.stat().st_mtime,reverse=True):
            s=read_json(p);r=p.parent;records=[read_json(x) for x in (r/'cases').glob('*/record.json')]
            if not s.get('source_name'):
                s['source_name']=read_json(r/'plan.json')['cases'][0]['source_label']
            s['completed']=sum(x['status']=='complete' for x in records);s['total']=s['choices']['count']
            s['cases']=[{'status':x['status'],'job_id':x.get('job_id'),'seconds':x.get('elapsed_seconds')} for x in records]
            plan=read_json(r/'plan.json')
            s['generation_parameters']=[{k:c.get(k) for k in ('id','steps','seed','width','height','fps','num_frames','prompt')} for c in plan['cases']]
            s['vlm']={}
            for key,relative in [('source','vlm/source_qwen38/caption.json'),('rewrite','vlm/rewrite_deepseek/rewrite.json'),('output','vlm_output_checks.json')]:
                f=r/relative
                if f.exists():s['vlm'][key]=read_json(f)
            s['url']='/runs/'+s['id']+'/' if (self.public/'runs'/s['id']/'index.html').exists() else None
            s['share_url']=(self.public_url.rstrip('/')+'/runs/'+s['id']+'/') if s['url'] and self.public_url else None
            rows.append(s)
        return rows

    def worker(self):
        while True:
            root=None
            with self.lock:
                for p in sorted((self.root/'jobs').glob('*/state.json'),key=lambda p:read_json(p)['created_at']):
                    s=read_json(p)
                    if s['status']=='queued':
                        root=p.parent;s.update(status='running',message='正在处理，当前账号逐条生成。');atomic_json(p,s);break
            if root is None:self.wake.wait(2);self.wake.clear();continue
            try:
                execute(root,self.public/'runs'/root.name)
                status='returned';message='已生成并完整解码。请对比原片检查效果，尚未自动判为合格。'
            except Exception:
                status='attention';message='任务未全部返回。已有结果保留；断线可恢复，失败或提交状态不明需要核查。'
            with self.lock:
                s=read_json(root/'state.json');s.update(status=status,message=message,updated_at=time.time());atomic_json(root/'state.json',s)

class Handler(RangeHandler):
    def __init__(self,*args,studio=None,**kw):self.studio=studio;super().__init__(*args,directory=str(studio.public),**kw)
    def log_message(self,*args):pass # 不在日志记录上传文件名、Prompt或鉴权。
    def list_directory(self,path):self.send_error(403);return None
    def permitted(self):
        host=self.headers.get('Host','');port=self.server.server_port
        allowed={'127.0.0.1','localhost'}|set(getattr(self.server,'studio_hosts',()))
        peer=ipaddress.ip_address(self.client_address[0])
        return (peer.is_private or peer.is_loopback) and host in {f'{h}:{port}' for h in allowed}
    def do_HEAD(self):
        if not self.permitted():return self.json_response(403,{'error':'请使用配置的本机或同WiFi链接。'})
        return super().do_HEAD()
    def do_GET(self):
        if not self.permitted():return self.json_response(403,{'error':'请使用配置的本机或同WiFi链接。'})
        path=urlsplit(self.path).path
        if path.startswith('/history/'):
            name=path.removeprefix('/history/').strip('/')
            if name not in {'h3-real-scene','h3-other-sources','h3-only-20'}:return self.json_response(404,{'error':'页面不存在。'})
            # 使用服务端配置的只读站点，避免同事的浏览器跳到自己的localhost。
            origin=urlsplit(self.studio.public_url or '')
            if not origin.netloc:return self.json_response(404,{'error':'未配置历史结果站点。'})
            self.send_response(302);self.send_header('Location',f'{origin.scheme}://{origin.netloc}/{name}/');self.end_headers();return
        if path=='/api/state':
            vlm=self.studio.vlm
            ready=not vlm or all(os.environ.get(vlm[k]['api_key_env']) for k in ('observer','rewriter'))
            return self.json_response(200,{'jobs':self.studio.states(),'options':options(),'model':'MiniMax H3 / Pro5000','serial':True,
                'vlm':{'enabled':bool(vlm),'ready':ready,'observer':vlm['observer']['model'] if vlm else None,'rewriter':vlm['rewriter']['model'] if vlm else None}})
        return super().do_GET()
    def do_POST(self):
        origin=urlsplit(self.headers.get('Origin',''))
        if not self.permitted() or origin.scheme!='http' or origin.netloc!=self.headers.get('Host') or self.headers.get('X-Studio-Request')!='1':
            return self.json_response(403,{'error':'请在同一个操作页面提交。'})
        slot=False
        try:
            path=urlsplit(self.path).path;n=int(self.headers.get('Content-Length','0'))
            if path=='/api/upload':
                if not 0<n<=256*1024**2:raise ValueError('视频上限256MB。')
                if self.headers.get('Content-Type')!='video/mp4':raise ValueError('请上传MP4视频。')
                slot=self.studio.upload_slots.acquire(blocking=False)
                if not slot:return self.json_response(429,{'error':'正在处理其他上传，请稍后再试。'})
                i=secrets.token_hex(16);folder=self.studio.root/'uploads'/i;folder.mkdir();target=folder/'source.mp4'
                # 分块写入，避免多份大视频在内存中堆积。
                self.connection.settimeout(120)
                try:
                    with target.open('xb') as f:
                        left=n
                        while left:
                            chunk=self.rfile.read(min(left,1024*1024))
                            if not chunk:raise ValueError('视频上传未完成。')
                            f.write(chunk);left-=len(chunk)
                    meta=inspect_upload(folder,unquote(self.headers.get('X-Filename','video.mp4')))
                    dest=self.studio.public/'uploads'/i;dest.mkdir()
                    for name in ['source.mp4','frame_0.png','frame_1.png','frame_2.png']:shutil.copy2(folder/name,dest/name)
                except Exception:
                    shutil.rmtree(folder);raise
                return self.json_response(200,dict(id=i,**meta))
            if not 0<n<32768:raise ValueError('请求大小无效。')
            d=json.loads(self.rfile.read(n))
            if path=='/api/preview':return self.json_response(200,{'prompt':prompt_for(validate_choices(d))})
            if path=='/api/generate':return self.json_response(200,self.studio.create(d))
            if path=='/api/resume':return self.json_response(200,self.studio.resume(d.get('id','')))
            return self.json_response(404,{'error':'接口不存在。'})
        except QueueFull as e:return self.json_response(429,{'error':str(e)})
        except ValueError as e:
            # 仅参数校验提示可回显；模型/HTTP错误仍使用下方统一提示。
            messages=('采样步数须为1—100的整数。','自定义Prompt最多8000字。','请选择是否让DeepSeek改写。','种子数量或数值不正确。')
            return self.json_response(400,{'error':str(e) if str(e) in messages else '提交未成功：请核对视频、选项和参考框。'})
        except (KeyError,TypeError):
            return self.json_response(400,{'error':'提交未成功：请核对视频、选项和参考框。失败或状态不明的任务不会自动重发，请查看记录。'})
        except Exception:return self.json_response(500,{'error':'处理失败，原任务和已完成结果保留。请查看本机运行记录。'})
        finally:
            if slot:self.studio.upload_slots.release()

def network_config(c):
    """只允许显式登记的私网地址；不会根据来访 Host 自动扩大开放范围。"""
    bind=c.get('listen_host','127.0.0.1')
    hosts=c.get('allowed_hosts',[])
    if bind!='127.0.0.1':
        if bind!='0.0.0.0':raise ValueError('共享模式请使用0.0.0.0并登记本机私网IP。')
        if not hosts:raise ValueError('共享模式需要allowed_hosts。')
    for host in hosts:
        ip=ipaddress.ip_address(host)
        if ip.version!=4 or not ip.is_private or ip.is_unspecified or ip.is_loopback or ip.is_multicast:
            raise ValueError('allowed_hosts只接受本机的私网IPv4地址。')
    return bind,hosts

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--port',type=int,default=8151);p.add_argument('--open',action='store_true');p.add_argument('--background',action='store_true',help='隐藏输入凭据后脱离终端运行，凭据只传入子进程环境');a=p.parse_args()
    c=load_task_settings(a.config,'background_studio');root=Path(c['root']);root.mkdir(parents=True,exist_ok=True)
    bind,hosts=network_config(c)
    if a.background:
        # 只检查锁，不初始化Studio，避免把仍在生成的任务误标为中断。
        with locked(root/'.studio.lock'):pass
        env=os.environ.copy()
        env['R2V_MAAS_USER']=env.get('R2V_MAAS_USER') or getpass.getpass('MaaS account (hidden): ')
        env['R2V_MAAS_PASSWORD']=env.get('R2V_MAAS_PASSWORD') or getpass.getpass('MaaS password (hidden): ')
        if c.get('vlm'):
            key_env=c['vlm']['observer']['api_key_env']
            env[key_env]=env.get(key_env) or getpass.getpass('MaaS VLM API Key (hidden, empty disables submission): ')
        args=[sys.executable,'-m','web.backend.background_studio','--config',str(Path(a.config).resolve()),'--port',str(a.port)]
        if a.open:args.append('--open')
        with (root/'service.log').open('ab') as log:
            child=subprocess.Popen(args,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        atomic_json(root/'service_process.json',{'pid':child.pid,'started_at':time.time()})
        print(f'后台服务已启动，PID {child.pid}；进度请看操作页。',flush=True)
        return
    # 整个队列只有一个实例；不能同时开两个服务消费同一队列。
    with locked(root/'.studio.lock'):
        os.environ['R2V_MAAS_USER']=os.environ.get('R2V_MAAS_USER') or getpass.getpass('MaaS account (hidden): ')
        os.environ['R2V_MAAS_PASSWORD']=os.environ.get('R2V_MAAS_PASSWORD') or getpass.getpass('MaaS password (hidden): ')
        studio=Studio(root,c['public'],c['service'],c.get('public_url'),c.get('max_pending',12),c.get('vlm'))
        from functools import partial
        server=ThreadingHTTPServer((bind,a.port),partial(Handler,studio=studio))
        server.studio_hosts=hosts
        threading.Thread(target=studio.worker,daemon=True).start()
        print(f'操作页已启动：http://127.0.0.1:{a.port}/',flush=True)
        for host in hosts:print(f'同WiFi操作页：http://{host}:{a.port}/',flush=True)
        if a.open:
            import webbrowser
            webbrowser.open(f'http://127.0.0.1:{a.port}/')
        server.serve_forever()

if __name__=='__main__':main()

"""本地合同/安全测试，不计入真实模型生成效果。"""
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request,urlopen,build_opener,ProxyHandler
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
from functools import partial
import cv2
import numpy as np
from video2data.common.storage.local import atomic_json, read_json
from video2data.workflows.generated_video_to_review.background_studio import inspect_upload,prepare,validate_choices,MODEL
from video2data.web.backend.background_studio import Studio,Handler,network_config

class StudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.b=Path(self.tmp.name)
        self.s=Studio(self.b/'work',self.b/'public',{'origin':'https://example.test'})
        self.uid='a'*32;self.up=self.s.root/'uploads'/self.uid;self.up.mkdir();v=cv2.VideoWriter(str(self.up/'source.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),24,(64,48))
        for i in range(48):v.write(np.full((48,64,3),i*3,dtype=np.uint8))
        v.release();inspect_upload(self.up,'original.mp4')
        self.d=dict(request_id='b'*32,upload_id=self.uid,scene='city',weather='day',subject='quadcopter',motion='left_right',count=1,crops=[None,[.25,.25,.5,.5],None])
    def tearDown(self):self.tmp.cleanup()
    def test_duplicate_request_keeps_same_plan_and_seed(self):
        a=self.s.create(self.d);p=self.s.job(a['id'])/'plan.json';before=p.read_bytes();b=self.s.create(self.d)
        self.assertEqual(a,b);self.assertEqual(before,p.read_bytes());self.assertEqual(len(self.s.states()),1)
        plan=read_json(p);c=plan['cases'][0];self.assertEqual(c['model'],MODEL);self.assertEqual(c['steps'],8)
        self.assertEqual(cv2.imread(c['reference_images'][1]).shape[:2],(24,32))
        self.assertIn('not the output background',c['prompt']);self.assertFalse(plan['require_caption'])
    def test_changed_source_rejected(self):
        with (self.up/'source.mp4').open('ab') as f:f.write(b'changed')
        with self.assertRaises(ValueError):self.s.create(self.d)
    def test_custom_prompt_is_sent_verbatim_without_rewrite(self):
        self.s.vlm={'observer':{'model':'qwen'},'rewriter':{'model':'deepseek'}}
        module='video2data.tasks.annotation.vlm_caption.background_studio'
        prompt='One civilian quadcopter flies over a snowy valley, in daylight.'
        with patch(module+'.observe',return_value={'caption':'observation'}) as observe,patch(module+'.rewrite') as rewrite:
            s=self.s.create(self.d|{'custom_prompt':prompt,'rewrite_prompt':False,'steps':12,'seeds':[42]})
        plan=read_json(self.s.job(s['id'])/'plan.json');case=plan['cases'][0]
        self.assertEqual(case['prompt'],prompt)
        self.assertEqual((case['steps'],case['seed']),(12,42))
        observe.assert_called_once();rewrite.assert_not_called()
        shown=self.s.states()[0]['generation_parameters'][0]
        self.assertEqual((shown['prompt'],shown['steps'],shown['seed']),(prompt,12,42))
    def test_custom_prompt_rewrite_does_not_restore_default_scene(self):
        self.s.vlm={'observer':{'model':'qwen'},'rewriter':{'model':'deepseek'}}
        module='video2data.tasks.annotation.vlm_caption.background_studio'
        with patch(module+'.observe',return_value={'caption':'observation'}),patch(module+'.rewrite',return_value={'h3_prompt':'rewritten snow flight'}) as rewrite:
            s=self.s.create(self.d|{'custom_prompt':'Snowy valley flight.','steps':4})
        text=read_json(self.s.job(s['id'])/'plan.json')['cases'][0]['prompt']
        self.assertIn('Snowy valley flight.',text);self.assertNotIn('public square',text)
        self.assertEqual(rewrite.call_args.args[1],'Snowy valley flight.')
    def test_advanced_parameter_validation(self):
        for delta in [{'steps':0},{'steps':101},{'steps':True},{'steps':1.5},{'custom_prompt':None},{'custom_prompt':'a'*8001},{'rewrite_prompt':'false'}]:
            with self.subTest(delta=str(delta)[:50]),self.assertRaises(ValueError):validate_choices(self.d|delta)
    def test_vlm_observation_and_rewrite_are_frozen_before_generation(self):
        self.s.vlm={'observer':{'model':'qwen'},'rewriter':{'model':'deepseek'}}
        module='video2data.tasks.annotation.vlm_caption.background_studio'
        with patch(module+'.observe',return_value={'caption':'real observation'}) as observer,patch(module+'.rewrite',return_value={'h3_prompt':'model rewrite'}) as rewrite:
            s=self.s.create(self.d)
        plan=read_json(self.s.job(s['id'])/'plan.json')
        self.assertTrue(plan['cases'][0]['prompt'].startswith('model rewrite'))
        self.assertIn('public square',plan['cases'][0]['prompt'])
        self.assertEqual(plan['vlm'],self.s.vlm)
        observer.assert_called_once();rewrite.assert_called_once()
        self.assertFalse((self.s.job(s['id'])/'cases').exists())
    def test_vlm_failure_never_creates_h3_queue_or_plan(self):
        self.s.vlm={'observer':{'model':'qwen'},'rewriter':{'model':'deepseek'}}
        with patch('video2data.tasks.annotation.vlm_caption.background_studio.observe',side_effect=RuntimeError('shared_http_401')):
            with self.assertRaises(RuntimeError):self.s.create(self.d)
        self.assertFalse((self.s.job(self.d['request_id'])/'plan.json').exists())
        self.assertEqual(self.s.states(),[])
    def test_shared_queue_limit_still_allows_idempotent_request(self):
        self.s.max_pending=1
        a=self.s.create(self.d)
        self.assertEqual(self.s.create(self.d),a)
        with self.assertRaises(ValueError):self.s.create(self.d|{'request_id':'c'*32})
        self.assertFalse((self.s.root/'jobs'/('c'*32)/'plan.json').exists())
    def test_network_requires_explicit_private_host(self):
        self.assertEqual(network_config({}),('127.0.0.1',[]))
        self.assertEqual(network_config({'listen_host':'0.0.0.0','allowed_hosts':['192.168.71.182']}),('0.0.0.0',['192.168.71.182']))
        for c in [{'listen_host':'0.0.0.0'}, {'listen_host':'0.0.0.0','allowed_hosts':['example.com']},{'allowed_hosts':['8.8.8.8']},{'allowed_hosts':['0.0.0.0']}]:
            with self.assertRaises(ValueError):network_config(c)
    def test_lan_host_origin_preview_upload_and_queue(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,studio=self.s));server.studio_hosts=['192.168.71.182']
        threading.Thread(target=server.serve_forever,daemon=True).start()
        base=f'http://127.0.0.1:{server.server_port}';host=f'192.168.71.182:{server.server_port}'
        headers={'Host':host,'Origin':'http://'+host,'X-Studio-Request':'1'}
        proxy_env={key:'http://127.0.0.1:1' for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']}
        proxy_env|={'no_proxy':'','NO_PROXY':''}
        with patch.dict(os.environ,proxy_env,clear=False):
            opener=build_opener(ProxyHandler({}))
            try:
                for wrong in [{'Host':'evil.test'},headers|{'Origin':'http://evil.test'},headers|{'Origin':'null'}]:
                    with self.assertRaises(HTTPError) as e:opener.open(Request(base+'/api/preview',data=b'{}',headers=wrong))
                    self.assertEqual(e.exception.code,403)
                result=json.load(opener.open(Request(base+'/api/preview',data=json.dumps(self.d).encode(),headers=headers)))
                self.assertIn('prompt',result)
                payload=(self.up/'source.mp4').read_bytes()
                uploaded=json.load(opener.open(Request(base+'/api/upload',data=payload,headers=headers|{'Content-Type':'video/mp4','X-Filename':'team.mp4'})))
                data=self.d|{'upload_id':uploaded['id']}
                first=json.load(opener.open(Request(base+'/api/generate',data=json.dumps(data).encode(),headers=headers)))
                second=json.load(opener.open(Request(base+'/api/generate',data=json.dumps(data).encode(),headers=headers)))
                self.assertEqual(first,second);self.assertEqual(first['status'],'queued');self.assertEqual(first['source_name'],'team.mp4')
                # 不启动worker：协议测试不能调用真实收费接口。
                self.assertEqual(len(self.s.states()),1)
            finally:server.shutdown();server.server_close()
    def test_invalid_controls_and_path_rejected(self):
        for delta in [dict(scene='invented'),dict(count=0),dict(count=4),dict(count=True),dict(duration_seconds=8),dict(duration_seconds=True),dict(crops=[[.9,0,.5,.5],None,None]),dict(crops=[[float('nan'),0,.1,.1],None,None])]:
            with self.assertRaises(ValueError):validate_choices(self.d|delta)
        with self.assertRaises(ValueError):self.s.job('../escape')
    def test_duration_is_frozen_in_frames_and_prompt(self):
        first=self.s.create(self.d|{'duration_seconds':5});five=read_json(self.s.job(first['id'])/'plan.json')['cases'][0]
        self.assertEqual((five['num_frames'],five['fps']),(124,24));self.assertIn('five-second',five['prompt'])
        second=self.s.create(self.d|{'request_id':'c'*32,'duration_seconds':15});fifteen=read_json(self.s.job(second['id'])/'plan.json')['cases'][0]
        self.assertEqual((fifteen['num_frames'],fifteen['fps']),(362,24));self.assertIn('fifteen-second',fifteen['prompt'])
    def test_resolution_and_explicit_seeds_are_preserved(self):
        s=self.s.create(self.d|{'resolution':'640x480','count':3,'seeds':[1,2,3]})
        rows=read_json(self.s.job(s['id'])/'plan.json')['cases']
        self.assertEqual([r['seed'] for r in rows],[1,2,3])
        self.assertTrue(all((r['width'],r['height'])==(640,480) for r in rows))
        for bad in [[1,2],[1,1,2],[True,2,3]]:
            with self.assertRaises(ValueError):validate_choices(self.d|{'count':3,'seeds':bad})
    def test_resume_unknown_cannot_duplicate_and_completed_is_noop(self):
        s=self.s.create(self.d);root=self.s.job(s['id']);p=root/'state.json';s.update(status='attention');atomic_json(p,s)
        atomic_json(root/'cases/variant_01/record.json',{'status':'submission_unknown'})
        with self.assertRaises(ValueError):self.s.resume(s['id'])
        atomic_json(root/'cases/variant_01/record.json',{'status':'complete','job_id':'j1'})
        s.update(status='returned');atomic_json(p,s);self.assertEqual(self.s.resume(s['id'])['status'],'returned')
    def test_restart_marks_running_resumable(self):
        s=self.s.create(self.d);s['status']='running';atomic_json(self.s.job(s['id'])/'state.json',s)
        other=Studio(self.s.root,self.s.public,self.s.service);self.assertEqual(other.states()[0]['status'],'interrupted')
        self.assertEqual(other.resume(s['id'])['status'],'queued')
    def test_orphan_plan_is_recovered_without_new_generation(self):
        s=self.s.create(self.d);(self.s.job(s['id'])/'state.json').unlink()
        other=Studio(self.s.root,self.s.public,self.s.service)
        self.assertEqual(len(other.states()),1);self.assertEqual(other.states()[0]['status'],'interrupted')
        self.assertEqual(other.resume(s['id'])['id'],s['id'])
    def test_http_write_origin_guard_and_preview_does_not_generate(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,studio=self.s));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}'
        try:
            for headers in [{},{'Origin':'http://other.test','X-Studio-Request':'1'}]:
                with self.assertRaises(HTTPError) as e:urlopen(Request(base+'/api/generate',data=json.dumps(self.d).encode(),headers=headers))
                self.assertEqual(e.exception.code,403)
            r=urlopen(Request(base+'/api/preview',data=json.dumps(self.d).encode(),headers={'Origin':base,'X-Studio-Request':'1'}));self.assertIn('prompt',json.load(r));self.assertEqual(self.s.states(),[])
        finally:server.shutdown();server.server_close()

if __name__=='__main__':unittest.main()

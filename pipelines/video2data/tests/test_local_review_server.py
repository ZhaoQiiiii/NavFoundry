from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
import requests
from video2data.common.storage.local import atomic_json
from video2data.web.backend.static_server import Handler

class ReviewServerTests(unittest.TestCase):
    def test_append_only_review_and_media_allowlist(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);public=root/'public';public.mkdir();batch=root/'batch';batch.mkdir()
            video=root/'video.mp4';video.write_bytes(b'0123456789')
            row=dict(sample_id='s',cohort='development',source=dict(path=str(video),sha256='hash'),pts=[0,1])
            atomic_json(batch/'input.json',dict(rows=[row],settings=dict(model=dict(model='fixture-model',api_key='private-test-value'))));atomic_json(batch/'index.json',dict(rows=[],review_count=0))
            server=ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,directory=str(public),review_root=batch))
            th=threading.Thread(target=server.serve_forever,daemon=True);th.start();base=f'http://127.0.0.1:{server.server_address[1]}'
            session=requests.Session();session.trust_env=False
            try:
                metadata=session.get(base+'/api/local-screening')
                self.assertEqual(metadata.json()['model_settings']['model'],'fixture-model')
                self.assertNotIn('private-test-value',metadata.text)
                r=session.get(base+'/api/local-screening/media?sample=s&kind=video',headers={'Range':'bytes=2-5'})
                self.assertEqual((r.status_code,r.content),(206,b'2345'))
                self.assertEqual(session.get(base+'/api/local-screening/media?sample=../../secret&kind=video').status_code,404)
                value=dict(sample_id='s',source_sha256='hash',confirmed_human=True,reviewer='isolated_test',label='normal')
                self.assertEqual(session.post(base+'/api/local-screening/review',json=value,headers={'Origin':'https://outside.invalid'}).status_code,403)
                for _ in range(2):self.assertEqual(session.post(base+'/api/local-screening/review',json=value).status_code,200)
                self.assertEqual(len(list((batch/'reviews').glob('*.json'))),2)
                value['confirmed_human']=False
                self.assertEqual(session.post(base+'/api/local-screening/review',json=value).status_code,400)
            finally:server.shutdown();server.server_close();th.join()

if __name__=='__main__':unittest.main()

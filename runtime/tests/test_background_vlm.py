import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from common.storage.local import read_json
from drone_pipeline.tasks.annotation.vlm_caption.background_studio import rewrite

class FakeClient:
    calls=0
    def __init__(self,c,require_vision=False):self.config=c;self.receipts=[]
    def post(self,payload,context):
        type(self).calls+=1;self.receipts.append({'seconds':1,'status':'succeeded'})
        return {'model':self.config['model'],'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'h3_prompt':'A peaceful civilian quadcopter approaches the observer in an overcast city square. Preserve the reference aircraft rigid structure, with one continuous camera shot.','explanation_zh':'保留外形参考，改成阴天城市。'})}}]}

class RewriteTests(unittest.TestCase):
    def test_cache_is_bound_to_observation_requirements_and_model(self):
        with tempfile.TemporaryDirectory() as temp,patch('drone_pipeline.tasks.annotation.vlm_caption.background_studio.SharedModelClient',FakeClient):
            FakeClient.calls=0;c={'model':'test-deepseek'};caption={'caption':'无人机从远处飞近。','source_sha256':'a'*64}
            a=rewrite(caption,'city square',temp,c)
            self.assertEqual(a,rewrite(caption,'city square',temp,c));self.assertEqual(FakeClient.calls,1)
            self.assertEqual(read_json(Path(temp)/'raw_response.json')['model'],'test-deepseek')
            for cap,base,config in [(caption,'ocean',c),(caption|{'source_sha256':'b'*64},'city square',c),(caption,'city square',{'model':'other'})]:
                with self.assertRaises(ValueError):rewrite(cap,base,temp,config)
            self.assertEqual(FakeClient.calls,1)

    def test_observer_rejects_truncated_response_and_preserves_it(self):
        import cv2,numpy as np
        from drone_pipeline.tasks.annotation.vlm_caption.scene_caption import caption_video
        class Truncated:
            config={'model':'Qwen3.8-Flash-Next'}
            def post(self,payload,context):
                assert payload['chat_template_kwargs']=={'enable_thinking':False}
                assert payload['reasoning_effort']=='none'
                return {'model':self.config['model'],'choices':[{'finish_reason':'length','message':{'content':'{"caption":"cut'}}]}
        with tempfile.TemporaryDirectory() as temp:
            video=Path(temp)/'source.mp4';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),24,(64,48))
            for i in range(24):writer.write(np.full((48,64,3),i,dtype=np.uint8))
            writer.release();out=Path(temp)/'observation'
            with self.assertRaisesRegex(ValueError,'caption_response_truncated'):caption_video(video,out,Truncated(),purpose='background_studio',samples=13)
            self.assertEqual(read_json(out/'raw_response.json')['choices'][0]['finish_reason'],'length')

if __name__=='__main__':unittest.main()

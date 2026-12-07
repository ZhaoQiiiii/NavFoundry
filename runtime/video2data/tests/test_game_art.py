"""只验真实执行所需的恢复、输入身份与后处理，不给伪模型评效果分。"""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

from video2data.common.storage.local import atomic_json,read_json,sha256
from video2data.workflows.generated_video_to_review.r2v_quality import run
from video2data.tasks.processing.standardize.video_effect import apply_video_effect


class GameArtTests(unittest.TestCase):
    def test_invalid_seed_is_rejected_before_a_paid_submission(self):
        from video2data.nav_generation.maas_v2v import MotionLab
        client=MotionLab.__new__(MotionLab)
        with patch.object(client,'json') as submit:
            with self.assertRaisesRegex(ValueError,'seed_must_be_uint32'):
                client.generate_references(['a','b'],seed=20261106100)
        submit.assert_not_called()

    def test_reference_images_are_real_inputs_and_recovery_does_not_resubmit(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);video=base/'source.mp4';video.write_bytes(b'video')
            images=[base/'a.png',base/'b.png']
            for i,p in enumerate(images):p.write_bytes(b'image'+bytes([i]))
            case={'id':'one','reference':str(video),'source_record':{},'generation_mode':'ref2av',
                'reference_images':list(map(str,images)),'prompt':'game prop','model':'h3',
                'width':768,'height':432,'fps':24,'seed':42,'num_frames':73,'steps':4}
            plan=base/'plan.json';atomic_json(plan,{'root':str(base/'run'),'service':{},'purpose':'test','cases':[case]})
            client=Mock();client.json.return_value={}
            client.upload_image.side_effect=[{'id':'a'},{'id':'b'}]
            client.generate_references.return_value={'id':'job','status':'queued'}
            parameters={k:case[k] for k in ['prompt','model','width','height','fps','seed','num_frames','steps']}
            client.job.return_value={'id':'job','status':'complete','video':'/out','input_assets':['a','b'],
                                     'parameters':{**parameters,'task':'ref2av'}}
            client.download.side_effect=lambda route,path:Path(path).write_bytes(b'output')
            with patch('video2data.workflows.generated_video_to_review.r2v_quality.probe',return_value={'streams':[{'codec_type':'video','nb_read_frames':'73'}]}):
                run(plan,client=client);run(plan,client=client)
                client.generate_references.assert_called_once_with(['a','b'],**parameters)
                self.assertFalse(read_json(base/'run/cases/one/record.json')['original_motion_supplied'])
                images[1].write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'identity_changed'):run(plan,client=client)

    def test_all_four_effects_decode_and_changed_effect_cannot_reuse_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);video=base/'source.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=768x432:rate=24',
                            '-frames:v','8','-c:v','mpeg4','-pix_fmt','yuv420p',str(video)],check=True)
            for effect in ['blur','compression','noise','low_resolution']:
                result=apply_video_effect(video,base/effect,effect)
                self.assertEqual(result['status'],'complete')
                self.assertEqual(int(result['output_probe']['streams'][0]['nb_read_frames']),8)
                self.assertEqual(apply_video_effect(video,base/effect,effect),result)
            with self.assertRaisesRegex(ValueError,'effect_identity_changed'):
                apply_video_effect(video,base/'blur','noise')

    def test_prepared_batch_has_fifty_cases_without_external_source_media(self):
        from scripts.video2data.generation.prepare_game_art import prepare
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);service=root/'service.json'
            atomic_json(service,{'service':{},'caption':{},'caption_ca_file':'ca',
                'generation':{'width':768,'height':432,'fps':24,'num_frames':73,'steps':4,'model':'h3'}})
            profile=read_json(prepare(service,root/'batch',root/'public'))
            self.assertEqual(len(profile['variations']),50)
            self.assertEqual(sum(x['category']=='imaging' for x in profile['variations']),12)
            self.assertEqual(profile['variations'][0]['change'],'机身和机翼统一改为橙色')
            self.assertEqual(len(profile['sources']),3)
            self.assertTrue(all('path' not in source for source in profile['sources']))

    def test_custom_unified_config_controls_sources_and_variations(self):
        import yaml
        from scripts.video2data.generation.prepare_game_art import prepare
        from video2data.tests.test_run_config import sectioned_config, valid_config
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);service=root/'service.json'
            atomic_json(service,{'service':{},'caption':{},'caption_ca_file':'ca',
                'generation':{'width':768,'height':432,'fps':24,'num_frames':73,'steps':4,'model':'h3'}})
            config=valid_config();config.update(sectioned_config())
            config['run']['work_root']=str(root/'work')
            config['run']['output_root']=str(root/'out')
            art=config['tasks']['game_art_variations']
            all_sources=[
                {'id':'white_model','label':'白模小飞机',
                 'style':'a clean untextured matte-white 3D clay render','seed':1},
                {'id':'stylized','label':'风格化小飞机',
                 'style':'a polished stylized 3D game asset','seed':2}]
            art['sources']=all_sources[:1]
            for key in ('material','background','lighting','imaging'):
                art[key]=art[key][:1]
            one=root/'site.yaml';one.write_text(yaml.safe_dump(config,sort_keys=False))
            profile=read_json(prepare(service,root/'batch',root/'public',config_path=one))
            self.assertEqual(len(profile['sources']),1)
            self.assertEqual(len(profile['variations']),4)
            art['sources']=all_sources[:2]
            two=root/'site2.yaml';two.write_text(yaml.safe_dump(config,sort_keys=False))
            profile=read_json(prepare(service,root/'batch2',root/'public2',config_path=two))
            self.assertEqual(len(profile['variations']),10)

    def test_stale_summary_cannot_claim_a_missing_caption_is_complete(self):
        from video2data.web.backend.r2v_quality import publish
        with tempfile.TemporaryDirectory() as tmp:
            top=Path(tmp);root=top/'run';folder=root/'cases/one';folder.mkdir(parents=True)
            source=top/'source.mp4';source.write_bytes(b'input')
            output=folder/'output.mp4';output.write_bytes(b'output')
            atomic_json(root/'plan.json',{'root':str(root),'output_mode':'direct_reference','limits':'test',
                'cases':[{'id':'one','reference':str(source),'generation_mode':'postprocess',
                    'source_id':'base','source_label':'base','category':'imaging','category_label':'effect',
                    'prompt':'test','prompt_zh':'test','repeat_of':None,
                    'source_record':{'reference_sha256':sha256(source)}}]})
            atomic_json(folder/'record.json',{'status':'complete','job_id':'local-test',
                'input_sha256':sha256(source),'output_sha256':sha256(output)})
            atomic_json(root/'visual_reviews.json',{'one':{'conclusion':'达到'}})
            atomic_json(top/'summary.json',{'cases':1,'successful_captions':1,'visual_review_counts':{'达到':1}})
            with self.assertRaisesRegex(ValueError,'summary_is_stale'):
                publish(root,top/'public')


if __name__=='__main__':unittest.main()

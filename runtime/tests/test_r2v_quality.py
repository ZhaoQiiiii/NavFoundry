"""本地伪服务只测试恢复与证据合同，不计入真实模型效果。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from common.storage.local import atomic_json, read_json, sha256
from drone_pipeline.nav_generation.maas_v2v import MotionLab
from drone_pipeline.workflows.generated_video_to_review.r2v_quality import run


class FakeService:
    calls = 0
    fail_after_submit = False
    def __init__(self, *a, **kw): pass
    def login(self): pass
    def json(self, *a, **kw): return {}
    def upload_video(self, *a): return {'id': 'upload1'}
    def enhance(self, *a, **kw):
        type(self).calls += 1
        if self.fail_after_submit: raise TimeoutError('accepted_but_response_lost')
        return {'id': 'job1', 'status': 'queued'}
    def job(self, *a):
        return {'id': 'job1', 'status': 'complete', 'video': '/output.mp4', 'parameters': {}}
    def download(self, route, path): Path(path).write_bytes(b'fake_complete_video')


class R2VResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.base = Path(self.tmp.name)
        source = self.base / 'source.mp4'; source.write_bytes(b'input')
        self.config = self.base / 'config.json'
        atomic_json(self.config, {'root': str(self.base / 'run'), 'purpose': 'test',
            'service': {'origin': 'https://example.test', 'login_origin': 'https://example.test',
                        'preview_port': 3020, 'ca_file': 'test.pem'},
            'cases': [{'id': 'one', 'reference': str(source), 'source_record': {},
                'prompt': 'test', 'width': 1280, 'height': 720, 'fps': 24, 'seed': 1}]})
        FakeService.calls = 0; FakeService.fail_after_submit = False
        self.patches = [patch('drone_pipeline.workflows.generated_video_to_review.r2v_quality.MotionLab', FakeService),
                        patch.dict('os.environ', {'R2V_MAAS_USER': 'test', 'R2V_MAAS_PASSWORD': 'test'}),
                        patch('drone_pipeline.workflows.generated_video_to_review.r2v_quality.probe',
                              return_value={'streams': [{'codec_type': 'video', 'nb_read_frames': '5'}]})]
        for p in self.patches: p.start()
    def tearDown(self):
        for p in self.patches: p.stop()
        self.tmp.cleanup()
    def test_completed_resume_does_not_generate_again(self):
        run(self.config); run(self.config)
        self.assertEqual(FakeService.calls, 1)
    def test_uncertain_submission_never_resubmits(self):
        FakeService.fail_after_submit = True
        with self.assertRaises(TimeoutError): run(self.config)
        run(self.config)
        self.assertEqual(FakeService.calls, 1)
        self.assertEqual(read_json(self.base/'run/cases/one/record.json')['status'], 'submission_unknown')
    def test_changed_reference_rejects_cache(self):
        run(self.config)
        (self.base/'source.mp4').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'case_identity_changed'): run(self.config)
        self.assertEqual(FakeService.calls, 1)
    def test_changed_output_rejects_cache(self):
        run(self.config)
        (self.base/'run/cases/one/output.mp4').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'completed_output_hash_changed'): run(self.config)
    def test_download_origin_guard(self):
        client = MotionLab.__new__(MotionLab); client.origin = 'https://example.test'
        with self.assertRaises(ValueError): client._url('https://other.test/video.mp4')
        self.assertEqual(client._url('/video.mp4'), 'https://example.test/video.mp4')

    def test_selection_change_cannot_hide_submitted_result(self):
        from drone_pipeline.tasks.evaluation.dataset_statistics.r2v_quality import selected_cases
        run(self.config)
        root = self.base/'run'
        atomic_json(root/'selection_update.json', {'reason': 'user_changed_prompt',
                                                  'not_submitted_case_ids': ['one']})
        with self.assertRaisesRegex(ValueError, 'cannot_exclude_submitted_case'):
            selected_cases(root, read_json(self.config))

    def test_resume_respects_cancelled_unsubmitted_cases(self):
        plan = read_json(self.config)
        plan['cases'].append({**plan['cases'][0], 'id': 'two'})
        atomic_json(self.config, plan)
        run(self.config, {'one'})
        root = self.base/'run'
        atomic_json(root/'selection_update.json', {'reason': 'user_changed_prompt',
                                                  'not_submitted_case_ids': ['two']})
        run(self.config)
        self.assertEqual(FakeService.calls, 1)
        self.assertFalse((root/'cases/two/record.json').exists())


class GenerationContractTests(unittest.TestCase):
    def test_missing_backend_name_uses_returned_route_not_2k_default(self):
        from drone_pipeline.tasks.evaluation.dataset_statistics.r2v_quality import generation_producer
        self.assertEqual(generation_producer({'service_result':{'model':None},'actual_parameters':{'model':'minimax-h3-pro5000-1-dynamic'}}),'MotionLab/minimax-h3-pro5000-1-dynamic')
        self.assertEqual(generation_producer({}),'MotionLab/unreported')
        self.assertEqual(generation_producer({'service_result':{'model':'reported-model'},'actual_parameters':{'model':'route'}}),'MotionLab/reported-model')
    def test_both_archive_and_source_manifest_are_supported(self):
        from common.contracts.manifest import validate_manifest
        import jsonschema
        payload = {'schema_version': 'test', 'producer_run_id': 'test', 'namespace': 'test',
                   'code_sha256': 'a' * 64, 'stage_history': [], 'training_eligible': False,
                   'purpose': 'review', 'code_manifest': [], 'files': [], 'work_root': '/tmp',
                   'inputs': [{'sample_id': 'test', 'kind': 'generated', 'path': '/tmp/test',
                               'sha256': 'b' * 64, 'generation_id': 'test', 'generation': {}}]}
        with self.assertRaises(jsonschema.ValidationError): validate_manifest('generation', payload)
        validate_manifest('generation', {**payload, 'source_archive_sha256': 'c' * 64})
        validate_manifest('generation', {**payload, 'source_manifest_sha256': 'd' * 64})


class ImageConditioningTests(R2VResumeTests):
    def image_plan(self):
        plan = read_json(self.config)
        image = self.base / 'first.png'; image.write_bytes(b'\x89PNG\r\n\x1a\nfixture')
        plan['cases'][0].update(generation_mode='i2av', conditioning_image=str(image),
                                model='h3-test', num_frames=73, steps=4)
        atomic_json(self.config, plan)
        return image

    def test_single_image_uses_image_endpoint(self):
        self.image_plan()
        params = {'model': 'h3-test', 'task': 'i2av'}
        with patch.object(FakeService, 'upload_image', return_value={'id': 'image1'}, create=True), \
             patch.object(FakeService, 'generate_image', return_value={'id': 'job1', 'status': 'queued'}, create=True) as generate, \
             patch.object(FakeService, 'job', return_value={'id': 'job1','status':'complete','video':'/output.mp4','parameters':params}):
            run(self.config); run(self.config)
        self.assertEqual(FakeService.calls, 0)
        generate.assert_called_once()
        self.assertEqual(generate.call_args.args, ('image1',))
        self.assertEqual(generate.call_args.kwargs['num_frames'], 73)
        self.assertFalse(read_json(self.base/'run/cases/one/record.json')['original_motion_supplied'])

    def test_image_change_invalidates_resume(self):
        image = self.image_plan()
        with patch.object(FakeService, 'upload_image', return_value={'id': 'image1'}, create=True), \
             patch.object(FakeService, 'generate_image', return_value={'id':'job1','status':'queued'}, create=True), \
             patch.object(FakeService, 'job', return_value={'id':'job1','status':'complete','video':'/output.mp4','parameters':{'model':'h3-test','task':'i2av'}}):
            run(self.config)
            image.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'case_identity_changed'):
                run(self.config)

    def test_adapter_does_not_send_image_to_regenerate(self):
        client = MotionLab.__new__(MotionLab)
        with patch.object(client, 'json', return_value={'id':'job'}) as send:
            client.generate_image('asset','prompt',768,432,24,1,'h3',73,4)
        self.assertEqual(send.call_args.args[0], '/api/generate-image')
        self.assertEqual(send.call_args.args[1]['input_assets'], ['asset'])


if __name__ == '__main__': unittest.main()


class ReferenceParameterTests(unittest.TestCase):
    def test_observed_frame_alignment_is_recorded(self):
        from drone_pipeline.nav_generation.maas_v2v import reference_parameter_adjustments
        request={'model':'minimax-h3-pro5000-1-dynamic','fps':24,'num_frames':361,'prompt':'test'}
        actual={**request,'num_frames':362}
        changes=reference_parameter_adjustments(request,actual)
        self.assertEqual(changes['num_frames']['requested'],361)
        self.assertEqual(request['num_frames'],361)
        for bad in [{**actual,'num_frames':360},{**actual,'prompt':'different'},
                    {**actual,'model':'other'}]:
            with self.assertRaises(RuntimeError):reference_parameter_adjustments(request,bad)
        with self.assertRaises(RuntimeError):
            reference_parameter_adjustments({**request,'model':'other'},{**actual,'model':'other'})

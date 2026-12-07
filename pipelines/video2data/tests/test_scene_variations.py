"""防止未知提交重复付费，以及改参数/改参考图后误用旧缓存。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from video2data.common.storage.local import atomic_json,sha256
from video2data.workflows.generated_video_to_review.scene_variations import video_job
from video2data.tasks.annotation.vlm_caption.scene_caption import caption_video


class SceneStageSafetyTests(unittest.TestCase):
    def test_unknown_submission_never_calls_service_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);atomic_json(folder/'record.json',{'status':'submission_unknown','parameters':{'seed':1}})
            client=Mock()
            with self.assertRaisesRegex(RuntimeError,'not_safe_to_resubmit'):video_job(client,folder,{'seed':1})
            self.assertEqual(client.mock_calls,[])

    def test_completed_result_reused_only_with_identical_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);output=folder/'output.mp4';output.write_bytes(b'completed')
            atomic_json(folder/'record.json',{'status':'complete','parameters':{'seed':1},'output_sha256':sha256(output)})
            client=Mock();video_job(client,folder,{'seed':1});self.assertEqual(client.mock_calls,[])
            with self.assertRaisesRegex(ValueError,'parameters_changed'):video_job(client,folder,{'seed':2})

    def test_changed_reference_blocks_completed_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);image=folder/'first.png';image.write_bytes(b'old')
            atomic_json(folder/'record.json',{'status':'complete','parameters':{},'input_files':[{'path':str(image),'sha256':sha256(image)}]})
            image.write_bytes(b'new')
            with self.assertRaisesRegex(ValueError,'reference_changed'):video_job(Mock(),folder,{})

    def test_caption_prompt_change_cannot_reuse_old_annotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);video=folder/'video.mp4';video.write_bytes(b'unchanged')
            atomic_json(folder/'caption.json',{'source_sha256':sha256(video),'model':'model-a'})
            atomic_json(folder/'request.json',{'system_prompt':'old prompt'})
            client=Mock();client.config={'model':'model-a'}
            with self.assertRaisesRegex(ValueError,'prompt_changed'):
                caption_video(video,folder,client)
            client.post.assert_not_called()

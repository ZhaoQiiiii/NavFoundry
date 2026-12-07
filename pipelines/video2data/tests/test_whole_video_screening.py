"""Whole-video ordering, observation isolation and neutral CLI context tests."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from video2data.common.inference.codex_cli import vision_call
from video2data.workflows.web_video_to_dataset import whole_video_screening as wf


class WholeVideoTests(unittest.TestCase):
    def test_first_pass_does_not_receive_intent_and_second_preserves_blind_facts(self):
        from video2data.tasks.annotation.vlm_caption import prompt_video_screening as protocol
        row=dict(source_frame_count=2,instruction='SECRET_DIRECTION',video_prompt='SECRET_TASK',
            task_spec={'motion':'SECRET_MOTION'},reference_image_status='missing')
        frames=[dict(source_frame=0,pts_s=0,width=832,height=480),dict(source_frame=1,pts_s=.04,width=832,height=480)]
        blind=protocol.user_prompt(row,{'window_id':'whole_video'},frames,'physical')
        self.assertNotIn('SECRET',blind)
        self.assertIn('完整原视频',wf.system('physical'))
        self.assertIn('prior_observation',wf.system('prompt'))

    def test_native_cli_does_not_reveal_task_in_context_or_attachment_names(self):
        observed=[]
        class FakeProcess:
            returncode=0
            def __init__(self,argv,**kwargs):
                observed.extend(argv)
                Path(argv[argv.index('--output-last-message')+1]).write_text('{"ok":true}')
            def communicate(self,prompt,timeout):
                return ('{"type":"thread.started","thread_id":"fresh"}\n','')
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);image=root/'landing_in_objects_secret.jpg';image.write_bytes(b'example')
            with patch('video2data.common.inference.codex_cli.subprocess.Popen',FakeProcess),patch('video2data.common.inference.codex_cli.session_identity',return_value={'actual':'gpt-6-luna','verified':True}):
                answer,receipt=vision_call(root/'call','gpt-6-luna','blind prompt',[image],
                    {'type':'object'},neutral_context=True)
            context=observed[observed.index('-C')+1]
            attachment=observed[observed.index('--image')+1]
            self.assertNotIn('landing',context);self.assertNotIn('landing',attachment)
            self.assertEqual(answer,{'ok':True});self.assertTrue(receipt['neutral_context'])
            self.assertFalse(Path(context).exists())


if __name__=='__main__':unittest.main()

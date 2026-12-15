"""Contract, isolation, recovery, and aggregation tests; no inference calls."""
import json
from pathlib import Path
import tempfile
import unittest

from video2data.common.storage.local import atomic_json,sha256
from video2data.common.inference.codex_cli import session_identity
from video2data.tasks.annotation.vlm_caption import prompt_video_screening as protocol
from video2data.tasks.processing.filter.prompt_video_evidence import assert_blind
from video2data.tasks.evaluation.dataset_statistics.prompt_video_screening import summarize
from video2data.workflows.screening.prompt_video_screening import cached


class StrictPromptVideoTests(unittest.TestCase):
    def answer(self):
        return dict(summary='相机前进，物体保持可见。',findings=[],checks=[
            dict(code=k,status='pass',reason='可见证据',evidence_frames=[0,3]) for k in protocol.CHECKS])

    def finding(self):
        return dict(category='object_movement',severity='problem',basis='unexplained_action',
            subject='门',reference='门框',before='门关闭',after='门打开',reason='未见可见开启原因',
            normal_explanation='未见推动或自动机制',quote='',start_frame=0,end_frame=3,
            evidence_frames=[0,3],region_bbox=[0,0,500,900],reference_bbox=[])

    def test_blind_input_rejects_nested_human_or_historical_answers(self):
        for value in [{'human':{}},{'rows':[{'human_status':'ok'}]},{'input':{'prior_results':[]}}]:
            with self.assertRaises(ValueError):assert_blind(value)
        assert_blind({'instruction':'向前','frames':[{'source_frame':0}]})

    def test_physical_input_excludes_prompt_task_and_labels(self):
        row=dict(source_frame_count=8,instruction='secret-intent',video_prompt='secret-prompt',
            task_spec={'task_id':'secret-task'},reference_image_status='missing')
        text=protocol.user_prompt(row,{'start_s':0},[dict(source_frame=0,pts_s=0,width=832,height=480)],'physical')
        self.assertNotIn('secret',text)

    def test_invented_frame_and_fabricated_prompt_quote_are_errors(self):
        value=self.answer();value['findings']=[self.finding()]
        value['findings'][0]['evidence_frames']=[0,99]
        with self.assertRaises(Exception):protocol.parse(value,[dict(source_frame=0),dict(source_frame=3)],'physical')
        value['findings'][0].update(evidence_frames=[0,3],basis='prompt_mismatch',quote='并不存在的原文')
        with self.assertRaises(ValueError):protocol.parse(value,[dict(source_frame=0),dict(source_frame=3)],'prompt',
            dict(instruction='向前',video_prompt='move forward'))

    def test_unexplained_opening_is_not_silently_downgraded(self):
        value=self.answer();value['findings']=[self.finding()]
        parsed=protocol.parse(value,[dict(source_frame=0),dict(source_frame=3)],'physical')
        result=summarize([dict(execution='succeeded',judgment=parsed)],1)
        self.assertEqual(result['status'],'reject')
        self.assertEqual(result['findings'][0]['basis'],'unexplained_action')

    def test_normal_peer_cannot_erase_candidate_and_failed_call_cannot_pass(self):
        normal=dict(execution='succeeded',judgment=self.answer())
        bad=self.answer();bad['findings']=[self.finding()]
        result=summarize([normal,dict(execution='succeeded',judgment=bad)],2)
        self.assertEqual(result['status'],'reject')
        self.assertFalse(result['training_eligible'])
        self.assertEqual(summarize([normal,dict(execution='failed')],2)['status'],'incomplete')
        self.assertEqual(summarize([],4)['execution'],'incomplete')

    def test_duplicate_checks_and_invalid_bbox_rejected(self):
        answer=self.answer();answer['checks'][1]=answer['checks'][0]
        with self.assertRaises(ValueError):protocol.parse(answer,[dict(source_frame=0),dict(source_frame=3)],'physical')
        answer=self.answer();answer['findings']=[self.finding()];answer['findings'][0]['region_bbox']=[900,0,100,300]
        with self.assertRaises(ValueError):protocol.parse(answer,[dict(source_frame=0),dict(source_frame=3)],'physical')

    def test_successful_cache_damage_is_not_reused(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);artifact=root/'attempt_001'/'answer.json';atomic_json(artifact,self.answer())
            atomic_json(root/'latest.json',dict(signature='sig',result={'execution':'succeeded'},
                artifacts=[dict(path='attempt_001/answer.json',sha256=sha256(artifact))]))
            self.assertEqual(cached(root,'sig')['execution'],'succeeded')
            with self.assertRaises(ValueError):cached(root,'other')
            artifact.write_text('{}')
            with self.assertRaises(ValueError):cached(root,'sig')

    def test_identity_is_from_actual_session_not_its_display_name(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=root/'2026/11/02/rollout-id123.jsonl';p.parent.mkdir(parents=True)
            p.write_text(json.dumps(dict(type='turn_context',payload={'model':'gpt-6-luna'}))+'\n')
            self.assertTrue(session_identity('id123','gpt-6-luna',root)['verified'])
            self.assertFalse(session_identity('id123','gpt-6.1-terra',root)['verified'])


def test_code_identity_tracks_current_screening_module():
    from pathlib import Path
    from video2data.tasks.processing.filter.prompt_video_evidence import CODE_FILES, code_identity
    assert "video2data/workflows/screening/prompt_video_screening.py" in CODE_FILES
    assert "video2data/workflows/web_video_to_dataset/prompt_video_screening.py" not in CODE_FILES
    assert code_identity(Path(__file__).resolve().parents[2])


if __name__=='__main__':unittest.main()

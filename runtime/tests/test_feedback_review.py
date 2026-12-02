import json
import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
from drone_pipeline.tasks.evaluation.dataset_statistics import feedback_review as report
from drone_pipeline.tasks.annotation.vlm_caption import feedback_criteria as op
from drone_pipeline.tasks.evaluation.dataset_statistics import feedback_criteria as ev


class FeedbackReviewTests(unittest.TestCase):
    def human(self, reasons, custom=''):
        return dict(sample_id='a',status='problem',issue_types=reasons,custom_reason=custom,notes='',task='t',task_name='任务',environment='indoor')

    def test_excluded_only_never_becomes_normal(self):
        row=report.human_row(self.human(['instruction_not_followed','incorrect_initial_image']))
        self.assertEqual(row['status'],'excluded');self.assertEqual(row['issue_types'],[])

    def test_mixed_and_free_text_preserved(self):
        row=report.human_row(self.human(['instruction_not_followed','object_movement'],'纹理在跳'))
        self.assertEqual(row['status'],'problem');self.assertEqual(row['issue_types'],['object_movement','__custom'])
        self.assertEqual(row['custom_reason'],'纹理在跳')

    def test_missing_reason_not_a_negative(self):
        self.assertEqual(report.human_row(self.human([]))['status'],'uncertain')

    def finding(self, phenomenon='entity_present', status='no_visible_anomaly'):
        return dict(lane='presence',summary='无人机首帧已有，随后没有异常变化。',evidence_frames=[0,1],findings=[dict(
            category='unrelated_drone',phenomenon=phenomenon,subject='无人机',reference='桌面',before='首帧桌上已有无人机',after='仍在桌上',
            observation='无人机连续可见',normal_explanation='始终存在',custom_reason='',first_frame_present='yes',
            start_frame=0,end_frame=1,evidence_frames=[0,1],physical_status=status)])

    def test_present_drone_not_a_physical_error(self):
        result=op.parse(json.dumps(self.finding()),'presence',[dict(frame=0),dict(frame=1)])
        self.assertEqual(result['findings'][0]['physical_status'],'no_visible_anomaly')
        wrong=op.parse(json.dumps(self.finding(status='anomaly')),'presence',[dict(frame=0),dict(frame=1)])
        self.assertEqual(wrong['findings'][0]['physical_status'],'uncertain')

    def test_first_frame_appearance_conflict_kept_for_review(self):
        result=op.parse(json.dumps(self.finding('spontaneous_appearance','anomaly')),'presence',[dict(frame=0),dict(frame=1)])
        self.assertEqual(result['findings'][0]['reported_physical_status'],'anomaly')
        self.assertEqual(result['findings'][0]['physical_status'],'uncertain')

    def test_excluded_code_cannot_be_model_output(self):
        v=self.finding();v['findings'][0]['category']='instruction_not_followed'
        with self.assertRaises(Exception):op.parse(json.dumps(v),'presence',[dict(frame=0),dict(frame=1)])

    def test_empty_custom_reason_uses_actual_model_observation(self):
        v=self.finding();v['findings'][0]['category']='__custom'
        r=op.parse(json.dumps(v),'presence',[dict(frame=0),dict(frame=1)])['findings'][0]
        self.assertEqual(r['custom_reason'],v['findings'][0]['observation'])
        self.assertIn('custom_reason_copied_from_model_observation',r['normalization_flags'])

    def test_declared_endpoints_are_references_not_invented_frames(self):
        v=self.finding();v['findings'][0].update(end_frame=3,evidence_frames=[0,1])
        r=op.parse(json.dumps(v),'presence',[dict(frame=i) for i in range(4)])['findings'][0]
        self.assertEqual(r['evidence_frames'],[0,1]);self.assertEqual(r['referenced_frames'],[0,1,3])
        v['findings'][0]['end_frame']=9
        with self.assertRaises(Exception):op.parse(json.dumps(v),'presence',[dict(frame=i) for i in range(4)])

    def test_out_of_range_frame_rejected(self):
        v=self.finding();v['findings'][0]['evidence_frames']=[0,9]
        with self.assertRaises(Exception):op.parse(json.dumps(v),'presence',[dict(frame=0),dict(frame=1)])

    def test_one_concrete_anomaly_not_suppressed_by_other_lanes(self):
        v=self.finding('shape_change','anomaly');parsed=op.parse(json.dumps(v),'presence',[dict(frame=0),dict(frame=1)])
        okay=dict(execution='succeeded',judgment={'findings':[]})
        result=ev.compare({},dict(presence=dict(execution='succeeded',judgment=parsed),motion=okay,stability=okay))
        self.assertEqual(result['physical_result'],'异常候选')
        self.assertFalse(result['training_eligible'])

    def test_not_run_and_failed_separate_from_normal(self):
        self.assertEqual(ev.compare({}, {})['physical_result'],'未执行')
        self.assertEqual(ev.compare({}, {'presence':{'execution':'failed'}})['physical_result'],'未完成')

    def test_cross_burst_difference_does_not_justify_rejection(self):
        raw=dict(physical_status='anomaly',evidence_frames=[0,1,90,91])
        guarded=report.evidence_policy(raw,'stability',[dict(frame=n,burst=0 if n<2 else 1) for n in [0,1,90,91]])
        self.assertEqual(guarded['physical_status'],'uncertain')
        self.assertEqual(raw['physical_status'],'anomaly')
        self.assertEqual(report.evidence_policy(raw,'presence',[])['physical_status'],'anomaly')

    def test_resume_continues_other_failures_if_first_retry_still_fails(self):
        from drone_pipeline.workflows.web_video_to_dataset import visual_criteria as workflow
        cfg={'settings':{'operator':'feedback_criteria','workers':2}}
        rows=[{'sample_id':'a'},{'sample_id':'b'}]
        attempts=[]
        def cached(root,cfg,row,lane):
            return {'execution':'succeeded'} if (row['sample_id'],lane)==('a','motion') else None
        def attempt(root,cfg,row,lane):
            attempts.append((row['sample_id'],lane))
            return {'execution':'failed' if (row['sample_id'],lane)==('a','presence') else 'succeeded'}
        with tempfile.TemporaryDirectory() as tmp, patch.object(workflow,'require_current',return_value=cfg), \
             patch.object(workflow,'read_json',return_value={'rows':rows}), \
             patch.object(workflow,'verified_result',side_effect=cached), \
             patch.object(workflow,'preflight',return_value={'ready':True}), \
             patch.object(workflow,'run_one',side_effect=attempt), \
             patch.object(workflow,'report',return_value={'execution_counts':{'succeeded':5,'failed':1}}), \
             patch.object(workflow,'lineage'):
            result=workflow.run(Path(tmp),2)
        self.assertEqual(result['status'],'partial')
        self.assertEqual(len(attempts),5)
        self.assertNotIn(('a','motion'),attempts)

if __name__=='__main__':unittest.main()

import json
import unittest
from pathlib import Path
import tempfile
from common.storage.local import atomic_json, sha256
from drone_pipeline.tasks.annotation.vlm_caption import visual_criteria as op
from drone_pipeline.tasks.evaluation.dataset_statistics import visual_criteria as ev
from drone_pipeline.workflows.web_video_to_dataset.visual_criteria import evidence_indices, signature, verified_result


class VisualCriteriaTests(unittest.TestCase):
    def test_all_samples_retained_only_reasons_excluded(self):
        source = [dict(sample_id='a', cohort='positive', retained_reason_codes=['instruction_not_followed','object_movement']),
                  dict(sample_id='b', cohort='positive', retained_reason_codes=['incorrect_initial_image']),
                  dict(sample_id='c', cohort='negative', retained_reason_codes=[])]
        rows = ev.select_rows(source)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]['evaluated_reasons'], ['object_movement'])
        self.assertEqual(rows[1]['evaluation_cohort'], 'excluded')
        self.assertEqual(rows[2]['evaluation_cohort'], 'negative')

    def finding(self, lane='presence'):
        return dict(lane=lane, summary='从第一帧起，独立无人机一直在桌上。', evidence_frames=[0,1], findings=[dict(
            kind='independent_drone',subject='无人机',first_frame_present='yes',start_frame=0,end_frame=1,evidence_frames=[0,1],
            observation='桌上的无人机连续可见。',reference='桌面边缘',normal_explanation='首帧就有，未见新增。',physical_status='no_visible_anomaly')])

    def test_first_frame_presence_is_not_physics_anomaly(self):
        value=self.finding(); parsed=op.parse(json.dumps(value),'presence',[dict(frame=0),dict(frame=1)])
        result=dict(execution='succeeded',judgment=parsed)
        row=dict(evaluated_reasons=['unrelated_drone'])
        empty=dict(execution='succeeded',judgment=dict(findings=[],metric_status='not_observed'))
        compared=ev.compare(row,dict(presence=result,motion=empty,stability=empty))
        self.assertTrue(compared['fact_comparison'][0]['observed_related_fact'])
        self.assertEqual(compared['physical_result'],'未检出明显异常')

    def test_out_of_bounds_evidence_rejected(self):
        value=self.finding();value['findings'][0]['evidence_frames']=[0,99]
        with self.assertRaises(Exception):op.parse(json.dumps(value),'presence',[dict(frame=0),dict(frame=1)])

    def test_frame_zero_claim_requires_frame_zero_evidence(self):
        value=self.finding();value['findings'][0].update(evidence_frames=[1,2],start_frame=1,end_frame=2)
        with self.assertRaisesRegex(ValueError,'first_frame'):op.parse(json.dumps(value),'presence',[dict(frame=i) for i in range(3)])

    def test_jitter_cannot_bridge_sampling_gaps(self):
        value=self.finding('stability');value['findings'][0].update(kind='camera_jitter',first_frame_present='uncertain',evidence_frames=[0,1,50],start_frame=0,end_frame=50)
        with self.assertRaisesRegex(ValueError,'consecutive'):
            op.parse(json.dumps(value),'stability',[dict(frame=i,burst=(0 if i<2 else 1)) for i in [0,1,50]])

    def test_sampling_covers_ends_and_preserves_bursts(self):
        pts=[i/24 for i in range(192)];overview,dense=evidence_indices(pts,dict(overview_fps=4,overview_max_frames=40,burst_frames=12))
        self.assertEqual((overview[0],overview[-1]),(0,191));self.assertEqual(len(dense),36)
        for b in set(dense.values()):
            ids=[i for i in dense if dense[i]==b];self.assertTrue(all(y-x==1 for x,y in zip(ids,ids[1:])))

    def test_failed_calls_not_reported_normal(self):
        row=dict(evaluated_reasons=['object_movement']);r=ev.compare(row,{})
        self.assertEqual(r['physical_result'],'未完成');self.assertIsNone(r['fact_comparison'][0]['observed_related_fact'])

    def test_resume_rejects_modified_success_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'samples'/'test'/'presence';folder.mkdir(parents=True)
            artifact=folder/'response.json';atomic_json(artifact,{'actual_model_reply':True})
            cfg=dict(code_sha256='frozen-code',settings={'model':'frozen-model'})
            row=dict(sample_id='test',source={'sha256':'source-hash'},overview=[{'frame':0,'sha256':'frame-hash'}])
            atomic_json(folder/'latest.json',dict(signature=signature(cfg,row,'presence'),
                artifacts=[dict(path=str(artifact.relative_to(root)),sha256=sha256(artifact))],result={'execution':'succeeded'}))
            self.assertEqual(verified_result(root,cfg,row,'presence')['execution'],'succeeded')
            atomic_json(artifact,{'actual_model_reply':'changed'})
            with self.assertRaisesRegex(ValueError,'artifact_damaged'):verified_result(root,cfg,row,'presence')

    def test_empty_inventory_derives_not_observed(self):
        raw=dict(lane='presence',summary='画面是树木和建筑，没有看见无人机或机身。',evidence_frames=[0,1],findings=[])
        parsed=op.parse(json.dumps(raw),'presence',[dict(frame=0),dict(frame=1)])
        self.assertEqual(parsed['metric_status'],'not_observed')

if __name__=='__main__':unittest.main()

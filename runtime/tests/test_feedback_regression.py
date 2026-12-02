import unittest
import json
from drone_pipeline.tasks.processing.filter.temporal_evidence import windows
from drone_pipeline.tasks.annotation.vlm_caption import feedback_temporal,feedback_criteria
from drone_pipeline.workflows.web_video_to_dataset.feedback_regression import status


class TemporalReviewTests(unittest.TestCase):
    def test_every_source_frame_covered_with_overlap(self):
        for n,fps in [(192,24),(124,24),(300,120),(8,2)]:
            pts=[i/fps for i in range(n)];ws=windows(pts)
            self.assertEqual(set(range(n)),set(i for w in ws for i in w))
            self.assertTrue(all(len(w)<=48 for w in ws))
            self.assertTrue(all(w==list(range(w[0],w[-1]+1)) for w in ws))
            self.assertTrue(all(a[0]<b[0]<=a[-1] for a,b in zip(ws,ws[1:])))

    def test_pts_reversal_rejected(self):
        with self.assertRaises(ValueError):windows([0.,.1,.05])

    def test_prompt_only_uses_same_output_contract(self):
        self.assertEqual(feedback_temporal.schema('motion',[0,1]),feedback_criteria.schema('motion',[0,1]))
        self.assertNotEqual(feedback_temporal.prompt('motion'),feedback_criteria.prompt('motion'))

    def test_disagreement_does_not_erase_anomaly(self):
        a=dict(execution='succeeded',judgment={'findings':[{'physical_status':'anomaly'}]})
        b=dict(execution='succeeded',judgment={'findings':[]})
        self.assertEqual(status([a,b]),'problem')
        self.assertEqual(status([b,{'execution':'failed'}]),'incomplete')

    def test_window_first_frame_metadata_does_not_erase_local_shape_evidence(self):
        finding=dict(category='__custom',phenomenon='shape_change',subject='部件',reference='同一表面',
            before='连接在左侧',after='连接改到右侧',observation='连接关系改变',normal_explanation='未见遮挡',
            custom_reason='部件变化',first_frame_present='yes',start_frame=108,end_frame=155,
            evidence_frames=[108,155],physical_status='anomaly')
        obj=dict(lane='motion',summary='局部连接变化',evidence_frames=[108,155],findings=[finding])
        parsed=feedback_temporal.parse(json.dumps(obj),'motion',[dict(frame=i) for i in range(108,156)])['findings'][0]
        self.assertEqual(parsed['physical_status'],'anomaly')
        self.assertEqual(parsed['first_frame_present'],'uncertain')
        self.assertEqual(parsed['reported_first_frame_present'],'yes')
        parsed=feedback_temporal.parse(json.dumps(obj),'motion',[dict(frame=0)]+[dict(frame=i) for i in range(108,156)])['findings'][0]
        self.assertEqual(parsed['physical_status'],'anomaly')
        obj['findings'][0].update(phenomenon='spontaneous_appearance',start_frame=0,end_frame=1,evidence_frames=[0,1])
        obj['evidence_frames']=[0,1]
        parsed=feedback_temporal.parse(json.dumps(obj),'motion',[dict(frame=0),dict(frame=1)])['findings'][0]
        self.assertEqual(parsed['physical_status'],'uncertain')


if __name__=='__main__':unittest.main()

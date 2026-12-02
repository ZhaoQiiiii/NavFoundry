"""候选清单不能漏样本、错配来源，或把助手判断升级成人工真值。"""
import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

from drone_pipeline.tasks.evaluation.dataset_statistics.assistant_visual import validate


class VisualLedgerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)/'source.mp4'
        self.path.write_bytes(b'content checked independently of label')
        self.manifest = {'rows':[dict(index=1,sample_id='one',
            source=dict(path=str(self.path),sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()),
            pts=[0,.5,1],selected_frames=[0,1,2])]}
        self.reviews = {'1':dict(sample_id='one',status='needs_review',observation='contact unclear',
            human_ground_truth=False,external_model_calls=0,viewed_frames=[0,1,2],
            suspect_interval_seconds=[.5,1])}

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_uncertain_stays_uncertain(self):
        self.assertEqual(validate(self.manifest,self.reviews,expected=1),{'needs_review':1})

    def test_missing_review_rejected(self):
        with self.assertRaisesRegex(ValueError,'review_population'):
            validate(self.manifest,{},expected=1)

    def test_source_mutation_rejected(self):
        self.path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'source_hash_changed'):
            validate(self.manifest,self.reviews,expected=1)

    def test_no_invented_human_truth_or_external_call(self):
        for field,value in [('human_ground_truth',True),('external_model_calls',1)]:
            v=copy.deepcopy(self.reviews);v['1'][field]=value
            with self.assertRaises(ValueError):validate(self.manifest,v,expected=1)

    def test_missing_endpoint_or_out_of_range_evidence(self):
        for value in [[1,2],[0,1,99]]:
            v=copy.deepcopy(self.reviews);v['1']['viewed_frames']=value
            with self.assertRaises(ValueError):validate(self.manifest,v,expected=1)

    def test_suspect_needs_real_time_range(self):
        for value in [None,[-1,1],[.5,2]]:
            v=copy.deepcopy(self.reviews);v['1']['suspect_interval_seconds']=value
            with self.assertRaises(ValueError):validate(self.manifest,v,expected=1)


if __name__=='__main__':unittest.main()

"""新增实验只能写自己的页面数据，不能把旧结果替换掉。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from drone_pipeline.tasks.evaluation.dataset_statistics.model_experiment import export


class ModelExperimentTests(unittest.TestCase):
    def fixture(self,tmp):
        root=Path(tmp)/'run';view=Path(tmp)/'view';root.mkdir();view.mkdir()
        h=dict(sample_id='s',id='s',task='t',task_name='测试',environment='indoor',prompt='',video_path='media/s.mp4',
               poster='',status='ok',issue_labels=[])
        def save(p,d):p.write_text(json.dumps(d))
        save(root/'input.json',dict(settings=dict(model=dict(model='Qwen3.5-4B'))))
        save(root/'index.json',dict(rows=[dict(sample_id='s',source_sha256='same',results={},physical_result='未执行',pts=[])],execution_counts={'not_executed':3}))
        save(root/'comparison_contract.json',dict(strict_model_ab=False))
        save(view/'feedback.json',dict(videos=[dict(h,source_sha256='same')]))
        return root,view,h

    def test_history_unchanged_and_not_training_approved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,view,h=self.fixture(tmp);before=(view/'feedback.json').read_bytes()
            with patch('drone_pipeline.tasks.evaluation.dataset_statistics.model_experiment.read_human',return_value=dict(videos=[h])),patch('drone_pipeline.tasks.evaluation.dataset_statistics.model_experiment.build_book'):
                r=export(root,view,'unused')
            self.assertEqual((view/'feedback.json').read_bytes(),before)
            self.assertEqual(r['statuses'],{'unreviewed':1})
            self.assertFalse(json.loads((root/'selection.json').read_text())['training_eligible'])

    def test_mismatched_source_fails_before_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,view,h=self.fixture(tmp);d=json.loads((root/'index.json').read_text());d['rows'][0]['source_sha256']='different';(root/'index.json').write_text(json.dumps(d))
            with patch('drone_pipeline.tasks.evaluation.dataset_statistics.model_experiment.read_human',return_value=dict(videos=[h])):
                with self.assertRaisesRegex(ValueError,'source_mismatch'):export(root,view,'unused')
            self.assertFalse((view/'qwen35_4b.json').exists())


if __name__=='__main__':unittest.main()

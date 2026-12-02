"""用户排除的是三个原因，不是把含有这些原因的视频整条丢掉。"""
import unittest
from drone_pipeline.tasks.evaluation.dataset_statistics.feedback_scope import select


class FeedbackScopeTests(unittest.TestCase):
    def row(self, sid, reasons, custom='', status='problem'):
        return dict(sample_id=sid, status=status, issue_types=reasons, custom_reason=custom, notes='')

    def test_mixed_reason_and_free_text_survive_exclusions(self):
        selected,missing,excluded=select([
            self.row('mixed',['instruction_not_followed','unrelated_drone','object_movement']),
            self.row('free',['incorrect_initial_image'],'画面抖动'),
            self.row('only',['instruction_not_followed','unrelated_drone','incorrect_initial_image']),
            self.row('missing',[]),self.row('normal',[],status='ok')])
        self.assertEqual([(r['sample_id'],codes) for r,codes in selected],
                         [('mixed',['object_movement']),('free',['__custom'])])
        self.assertEqual([r['sample_id'] for r in missing],['missing'])
        self.assertEqual([r['sample_id'] for r in excluded],['only'])


if __name__=='__main__':unittest.main()

"""人标口径回归：混合原因、待确认、来源冲突均不能被统计吞掉。"""
import copy
import unittest
from video2data.tasks.evaluation.dataset_statistics.human_feedback_comparison import compare, FeedbackHTML


def fixture():
    def human(sid,status,issues=(),custom=''):
        return dict(sample_id=sid,status=status,issue_types=list(issues),issue_labels=list(issues),custom_reason=custom,video_path=f'videos/{sid}.mp4')
    h=dict(total=5,statuses={'ok':1,'problem':4},reviewer='frank',exported_at='2026-10-04',source_file='source.json',videos=[
        human('mixed','problem',['instruction_not_followed','object_movement']),
        human('instruction','problem',['instruction_not_followed']),human('blank','problem'),
        human('custom','problem',custom='画面视角抖动'),human('normal','ok')])
    model=dict(rows=[dict(sample_id=r['sample_id'],source_path='/data/'+r['sample_id']+'.mp4',source_sha256=r['sample_id']+'hash',all_checks_complete=True,status='no_visible_anomaly') for r in h['videos']])
    return h,model,copy.deepcopy(model)


class TestHumanFeedback(unittest.TestCase):
    def test_mixed_label_and_abstention(self):
        h,a,b=fixture();a['rows'][0]['status']='abnormal';b['rows'][0]['status']='review'
        a['rows'][1]['status']='abnormal'; b['rows'][4]['status']='abnormal'
        before=copy.deepcopy((h,a,b));r=compare(h,a,b)
        self.assertEqual((h,a,b),before)
        self.assertEqual(r['cohorts'],dict(positive=2,instruction_only=1,missing_reason=1,negative=1))
        self.assertEqual(r['metrics']['old']['recall'],.5)
        self.assertEqual(r['metrics']['old']['flagged_excluded'],1)
        self.assertEqual(r['metrics']['old']['flagged_agreement'],1)
        self.assertEqual(r['metrics']['new']['recall'],0)
        self.assertEqual(r['metrics']['new']['recall_including_review'],.5)
        self.assertEqual(r['metrics']['new']['negative_flagged'],1)
        self.assertEqual(r['rows'][0]['retained_reason_codes'],['object_movement'])

    def test_pending_is_not_missed_or_passed(self):
        h,a,b=fixture();b['rows'][0]['all_checks_complete']=False
        r=compare(h,a,b)
        self.assertEqual(r['metrics']['new']['pending'],1)
        self.assertEqual(r['metrics']['new']['missed'],1)

    def test_identity_mismatches_fail_closed(self):
        for mutation in ['duplicate','hash','filename','conflicting_label','summary']:
            h,a,b=fixture()
            if mutation=='duplicate':h['videos'].append(h['videos'][0])
            elif mutation=='hash':b['rows'][0]['source_sha256']='changed'
            elif mutation=='filename':h['videos'][0]['video_path']='different.mp4'
            elif mutation=='conflicting_label':h['videos'][4]['issue_types']=['object_movement']
            else:h['statuses']['ok']=2
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):compare(h,a,b)

    def test_missing_labels_no_accuracy_number(self):
        h,a,b=fixture();h['videos']=[h['videos'][2]];h['total']=1;h['statuses']={'problem':1}
        a['rows']=[a['rows'][2]];b['rows']=[b['rows'][2]]
        r=compare(h,a,b)
        self.assertIsNone(r['metrics']['old']['recall'])
        self.assertIsNone(r['metrics']['old']['flagged_agreement'])

    def test_read_only_embedded_json(self):
        parser=FeedbackHTML();parser.feed('<script>alert(1)</script><script id="feedback-data" type="application/json">{"videos":[]}</script>')
        self.assertEqual(''.join(parser.parts),'{"videos":[]}')
        self.assertEqual(parser.matches,1)

class TestHumanReportRoute(unittest.TestCase):
    def test_only_matching_sources_are_exposed(self):
        import tempfile, json
        from unittest.mock import patch
        from video2data.web.backend.annotation_comparison import dispatch
        class Server:
            def reply(self,status,payload):self.status=status;self.payload=payload
        with tempfile.TemporaryDirectory() as tmp:
            from pathlib import Path
            root=Path(tmp)
            row=dict(sample_id='s',source_sha256='hash',task='task',dataset='d',candidate=False,
                     old_screening={},new_screening={},caption={'execution':'succeeded'})
            (root/'index.json').write_text(json.dumps({'rows':[row]}))
            report_path=root/'human.json';report_path.write_text(json.dumps({'rows':[{'sample_id':'s','source_sha256':'hash'}]}))
            plan=dict(annotation_comparison=tmp,human_feedback_comparison=str(report_path));server=Server()
            with patch('video2data.web.backend.annotation_comparison.report',return_value={}):
                dispatch(server,'/api/annotation-comparison',{},plan)
                self.assertEqual(server.status,200)
                self.assertEqual(server.payload['human_comparison']['rows'][0]['sample_id'],'s')
                report_path.write_text(json.dumps({'rows':[{'sample_id':'s','source_sha256':'changed'}]}))
                dispatch(server,'/api/annotation-comparison',{},plan)
                self.assertEqual(server.status,404)

if __name__=='__main__':unittest.main()

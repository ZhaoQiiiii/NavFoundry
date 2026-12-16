"""分页只改展示：原人标口径和各轮冻结统计都必须保持不变。"""
import json
from pathlib import Path
import tempfile
import unittest
from video2data.shared.tasks.evaluation.dataset_statistics.feedback_book import build, DATA


class FeedbackBookTests(unittest.TestCase):
    def test_original_first_and_saved_results_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'media').mkdir();(root/'media/a.mp4').write_bytes(b'fixture')
            human=dict(total=1,statuses={'problem':1},videos=[dict(sample_id='a',video_path='old/a.mp4',poster='old/a.jpg',
                       status='problem',issue_types=['instruction_not_followed'])])
            source=root/'source.html'
            source.write_text('<html><main></main><script id="feedback-data" type="application/json">'+json.dumps(human)+
                '</script><script>(()=>{function openVideo(v){}\n refresh(true);\n})();</script></html>')
            result=dict(id='v3',total=1,statuses={'ok':1},videos=[dict(sample_id='a',video_path='media/a.mp4',status='ok')])
            saved=json.dumps(result).encode();(root/'v3.json').write_bytes(saved)
            build(root,source)
            manifest=json.loads((root/'book_manifest.json').read_text())
            self.assertEqual([p['id'] for p in manifest['pages']],['original','v3'])
            self.assertEqual((root/'v3.json').read_bytes(),saved)
            displayed=json.loads(DATA.search((root/'index.html').read_text())[2])
            self.assertEqual(displayed['statuses'],human['statuses'])
            self.assertEqual(displayed['videos'][0]['issue_types'],['instruction_not_followed'])
            self.assertEqual(displayed['videos'][0]['video_path'],'media/a.mp4')
            self.assertEqual(json.loads(DATA.search(source.read_text())[2]),human)
            for name in ['feedback_book.js','feedback_book.css','feedback_review.js']:
                self.assertTrue((root/name).is_file(),name)
            page=(root/'v3.html').read_text()
            for name in ['feedback_book.js','feedback_book.css','feedback_review.js']:
                self.assertIn(name,page)


if __name__=='__main__':unittest.main()

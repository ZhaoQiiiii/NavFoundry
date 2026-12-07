"""单图适配必须保留所有源帧及其时间，不得静默截断或用损坏证据。"""
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from video2data.common.storage.local import sha256
from video2data.tasks.annotation.vlm_caption.visual_criteria import contact_sheet


class ContactSheetTests(unittest.TestCase):
    def evidence(self,root):
        result=[]
        for i in range(7):
            path=root/f'{i}.jpg';Image.new('RGB',(320,180),(i*30,0,0)).save(path)
            result.append(dict(frame=i*6,pts=i/4,path=str(path),sha256=sha256(path)))
        return result

    def test_full_chronology_geometry_and_persisted_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ev=self.evidence(root);r=contact_sheet(ev,root,{})
            self.assertEqual([e['frame'] for e in r['tiles']],[e['frame'] for e in ev])
            self.assertEqual([e['pts'] for e in r['tiles']],[e['pts'] for e in ev])
            self.assertEqual(len(r['tiles']),7)
            self.assertEqual(r['sha256'],sha256(root/'contact_sheet.jpg'))
            self.assertFalse(r['frame_sampling_changed'])
            for e in r['tiles']:
                x,y,xx,yy=e['image_box'];self.assertAlmostEqual((xx-x)/(yy-y),320/180,places=2)
                self.assertTrue(0<=x<xx<=r['size'][0] and 0<=y<yy<=r['size'][1])

    def test_reject_corrupt_frame_and_reversed_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ev=self.evidence(root)
            with self.assertRaisesRegex(ValueError,'chronological'):contact_sheet(ev[::-1],root,{})
            Path(ev[-1]['path']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'evidence_changed'):contact_sheet(ev,root,{})


if __name__=='__main__':unittest.main()

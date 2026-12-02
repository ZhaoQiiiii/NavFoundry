import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import cv2
from common.storage.local import atomic_json,sha256
from drone_pipeline.tasks.annotation.vlm_caption import local_screening as model
from drone_pipeline.tasks.processing.filter import local_evidence as media
from drone_pipeline.tasks.evaluation.dataset_statistics import local_screening as ev
from drone_pipeline.workflows.web_video_to_dataset import local_screening as wf

class LocalEvidenceTests(unittest.TestCase):
    def test_regions_fixed_union_and_clamped(self):
        obj=dict(id='x',name='box',observations=[dict(bbox=[100,100,200,300],reference_bbox=[]),dict(bbox=[800,100,950,300],reference_bbox=[600,400,800,500])])
        box=media.fixed_regions([obj],1000,1000)[0]
        self.assertEqual(box['frame_policy'],'fixed_source_coordinates')
        self.assertLessEqual(box['box'][0],100);self.assertGreaterEqual(box['box'][2],950)
        self.assertEqual(box['box'][2],1000)

    def test_local_images_stay_separate_and_fixed_within_window(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);frames=[]
            for i in range(3):
                p=root/f'{i}.png';cv2.imwrite(str(p),np.full((200,300,3),80,np.uint8));frames.append(dict(frame=i,pts=i*.1,path=str(p),sha256=sha256(p)))
            obs=lambda x:dict(frame=0,bbox=[x,100,x+100,500],reference_bbox=[])
            loc={'objects':[dict(id='a',name='a',observations=[obs(100)]),dict(id='b',name='b',observations=[obs(600)])]}
            result=media.window_crops(dict(frames=frames,width=300,height=200),loc,frames,root/'crop')
            self.assertEqual(len(result['frames']),6)
            self.assertEqual(len({tuple(e['box']) for e in result['frames'] if e['object_id']=='a'}),1)
            self.assertTrue(all(max(cv2.imread(e['path']).shape[:2])==832 for e in result['frames']))
            self.assertEqual(result,media.window_crops(dict(frames=frames,width=300,height=200),loc,frames,root/'crop'))
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=6) as pool:
                rs=list(pool.map(lambda _:media.window_crops(dict(frames=frames,width=300,height=200),loc,frames,root/'parallel'),range(6)))
            self.assertTrue(all(x==rs[0] for x in rs))

    def test_transport_windows_cover_every_original_frame(self):
        frames=[dict(frame=i,pts=i/24,sha256=str(i),path='unused') for i in range(192)]
        row=dict(pts=[i/24 for i in range(192)],overview=frames[::4]+[frames[-1]])
        tasks=wf.tasks(row,dict(decoded=dict(frames=frames)))
        self.assertTrue(all(len(t['evidence'])<=16 for t in tasks))
        dense=[t for t in tasks if t['name'].startswith('continuous')]
        self.assertEqual(set(range(192)),{e['frame'] for t in dense for e in t['evidence']})
        self.assertEqual(tasks[0]['evidence'][0]['frame'],0)
        self.assertEqual(tasks[0]['evidence'][-1]['frame'],191)

    def test_localization_rejects_frame_invention_and_bad_box(self):
        o=dict(frame=0,bbox=[200,100,100,300],contacts=[],reference_bbox=[],plane='unknown',coplanar=False,reference_description='')
        v=dict(summary='',objects=[dict(id='x',name='table',parts=[],observations=[o])])
        with self.assertRaises(ValueError):model.validate_localization(v,[dict(frame=0)])
        o['bbox']=[100,100,200,300];o['frame']=99
        with self.assertRaises(Exception):model.validate_localization(v,[dict(frame=0)])

    def test_candidate_not_overridden_and_quality_separate(self):
        def r(phen,status):return dict(execution='succeeded',judgment=dict(findings=[dict(phenomenon=phen,physical_status=status)]))
        s=ev.summarize([r('shape_change','uncertain'),r('ordinary_motion','no_visible_anomaly')])
        self.assertEqual(s['status'],'candidate')
        self.assertEqual(ev.summarize([r('camera_jitter','anomaly')])['status'],'not_detected')
        self.assertEqual(ev.summarize([dict(execution='failed')])['status'],'incomplete')

    def test_human_identity_source_and_time_required(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);atomic_json(root/'input.json',dict(rows=[dict(sample_id='x',source=dict(sha256='hash'),pts=[0.,1.])]))
            data=dict(sample_id='x',source_sha256='hash',label='anomaly',confirmed_human=True,reviewer='tester',issue_type='object_drift',subject='table',notes='relative slide',start=0.,end=.8)
            ev.save_review(root,data);self.assertEqual(len(ev.labels(root)),1)
            data['end']=8
            with self.assertRaises(ValueError):ev.save_review(root,data)
            data.update(end=.8,confirmed_human=False)
            with self.assertRaises(ValueError):ev.save_review(root,data)

    def test_no_labels_cannot_release_full_batch(self):
        data=ev.evaluate([],{},'B');self.assertFalse(data['full_batch_allowed'])
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):wf.require_gate(Path(t),'holdout',['B'])

    def test_success_cache_reused_damage_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            def call(p):p.mkdir();atomic_json(p/'result.json',dict(ok=True));return dict(execution='succeeded')
            root=Path(t)/'call';wf.attempt(root,'sig',call)
            with patch.object(wf,'cached',wraps=wf.cached):
                self.assertEqual(wf.attempt(root,'sig',lambda p:self.fail('repeated call'))['execution'],'succeeded')
            (root/'attempt_001/result.json').write_text('{}')
            with self.assertRaises(ValueError):wf.attempt(root,'sig',call)

    def test_arms_keep_prompt_and_schema_controlled(self):
        captured=[]
        def fake(*args,**kwargs):captured.append((args,kwargs));return {}
        with patch.object(model,'request',side_effect=fake):
            for arm in wf.ARMS:model.inspect('x',[dict(frame=0)],'motion',arm,{}, {},[],[] if arm=='C' else None)
        self.assertEqual(captured[0][0][3],captured[1][0][3]);self.assertEqual(captured[1][0][3],captured[2][0][3])
        self.assertNotEqual(captured[1][0][3],captured[3][0][3])
        self.assertTrue(all(x[0][5]==captured[0][0][5] for x in captured))

    def test_cross_version_reuse_requires_identical_request_and_raw_result(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);im=root/'frame.jpg';im.write_bytes(b'fixed-image')
            e=[dict(frame=0,pts=0.,path=str(im),sha256=sha256(im))];prior=root/'old';a=prior/'attempt_001';a.mkdir(parents=True)
            q=dict(prompt='fixed',model={'model':'x'},settings={'temperature':0},evidence=e,crops=[],tracking=None,human_labels_in_request=False)
            atomic_json(a/'request.json',q);atomic_json(a/'response.json',{'choices':[{'message':{'content':'{"ok":true}'}}]})
            atomic_json(prior/'latest.json',dict(result=dict(execution='succeeded',judgment={'ok':True},seconds=12),artifacts=[dict(path=str(p.relative_to(prior)),sha256=sha256(p)) for p in a.glob('*.json')]))
            kwargs=dict(evidence=e,prompt='fixed',model={'model':'x'},settings={'temperature':0},parser=json.loads)
            value=model.reuse(prior,root/'new',**kwargs)
            self.assertTrue(value['reused']);self.assertEqual(value['original_seconds'],12);self.assertEqual(value['seconds'],0)
            self.assertIsNone(model.reuse(prior,root/'changed',**{**kwargs,'prompt':'different'}))
            self.assertIsNone(model.reuse(prior,root/'changed-model',**{**kwargs,'model':{'model':'y'}}))

    def test_tracking_rigid_plane_vs_contact_slip(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);rng=np.random.default_rng(42);im=rng.integers(0,256,(180,240,3),dtype=np.uint8)
            # Textured plane translates one pixel/frame; object independently slips two more.
            obj=im[100:135,100:135].copy();frames=[]
            for i in range(8):
                frame=cv2.warpAffine(im,np.float32([[1,0,i],[0,1,0]]),(240,180))
                frame[100:135,100+3*i:135+3*i]=obj
                p=root/f'{i}.png';cv2.imwrite(str(p),frame);frames.append(dict(frame=i,pts=i/24,path=str(p),sha256=sha256(p)))
            loc=dict(objects=[dict(id='obj',name='test',observations=[dict(frame=0,bbox=[400,520,620,800],reference_bbox=[20,30,950,490],contacts=[[480,650]],plane='ground',coplanar=True)])])
            result=media.track(dict(frames=frames),loc,root/'track')
            self.assertIsNone(result['physical_verdict']);self.assertTrue(result['valid'])
            self.assertGreater(result['objects'][0]['max_contact_residual_px'],5)
            # Control: same object and ground move together under camera translation.
            for i,e in enumerate(frames):
                cv2.imwrite(e['path'],cv2.warpAffine(im,np.float32([[1,0,i],[0,1,0]]),(240,180)))
            rigid=media.track(dict(frames=frames),loc,root/'rigid')
            self.assertTrue(rigid['valid'])
            self.assertLess(rigid['objects'][0]['max_contact_residual_px'],1.)
            def no_inliers(a,b,*args):return np.eye(3),np.zeros((len(a),1),np.uint8)
            with patch.object(cv2,'findHomography',side_effect=no_inliers):
                invalid=media.track(dict(frames=frames),loc,root/'no-inliers')
                self.assertFalse(invalid['valid'])
                self.assertIsNone(invalid['objects'][0]['frames'][0]['median_reference_error_px'])
            loc['objects'][0]['observations'][0]['coplanar']=False
            result=media.track(dict(frames=frames),loc,root/'invalid')
            self.assertFalse(result['valid']);self.assertIsNone(result['physical_verdict'])

if __name__=='__main__':unittest.main()

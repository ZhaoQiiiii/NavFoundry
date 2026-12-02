"""The overlay changes scheduling, not the model evidence or judgment protocol."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import time
import unittest

from drone_pipeline.workflows.web_video_to_dataset.parallel_prompt_screening import process_sample


class ParallelPromptTests(unittest.TestCase):
    def test_four_workers_bound_active_calls_and_keep_phases_ordered(self):
        guard=threading.Lock();active=0;peak=0;seen={}
        def call(root,lane,row,window,phase,retry_failed):
            nonlocal active,peak
            with guard:
                active+=1;peak=max(peak,active)
                seen.setdefault(row['sample_id'],[]).append(phase)
            time.sleep(.02)
            with guard:active-=1
        with tempfile.TemporaryDirectory() as t:
            rows=[dict(sample_id=str(i),windows=[dict(window_id='w')]) for i in range(8)]
            stop=threading.Event()
            with ThreadPoolExecutor(max_workers=4) as pool:
                fs=[pool.submit(process_sample,Path(t),'luna',r,stop,call) for r in rows]
                self.assertTrue(all(f.result() for f in fs))
            self.assertEqual(peak,4)
            self.assertTrue(all(v==['prompt','physical'] for v in seen.values()))
            self.assertFalse(list(Path(t).glob('models/luna/active/*.json')))

    def test_pause_finishes_current_call_without_starting_next(self):
        seen=[];stop=threading.Event()
        def call(*args,**kwargs):seen.append(args[4]);stop.set()
        with tempfile.TemporaryDirectory() as t:
            row=dict(sample_id='x',windows=[dict(window_id='w')])
            self.assertFalse(process_sample(Path(t),'terra',row,stop,call))
            self.assertEqual(seen,['prompt'])


if __name__=='__main__':unittest.main()

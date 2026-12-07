"""Bounded concurrency overlay for an already-frozen Prompt/video experiment.

The judging implementation, prompts, images and successful call artifacts are
reused unchanged. Only scheduling changes. SIGUSR1 requests a graceful pause:
in-flight calls finish and queued work stops before making another request.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import signal
import threading
import time

from video2data.common.storage.local import atomic_json, locked, read_json, sha256
from video2data.workflows.web_video_to_dataset import prompt_video_screening as base


def process_sample(root, lane, row, stopping, execute=None):
    execute = execute or base.execute_call
    for window in row['windows']:
        for phase in ['prompt', 'physical']:
            if stopping.is_set():
                return False
            active = Path(root)/'models'/lane/'active'/f'{threading.get_native_id()}.json'
            atomic_json(active, dict(sample_id=row['sample_id'], window_id=window['window_id'],
                phase=phase, started_at=time.time(), scheduler_pid=os.getpid(),
                expected_model=base.protocol.MODELS[lane]))
            try:
                execute(root, lane, row, window, phase, retry_failed=True)
            finally:
                active.unlink(missing_ok=True)
    return True


def schedule(root, lane, workers=4, max_passes=3):
    root=Path(root).resolve()
    if lane not in {'terra','luna'} or not 1<=workers<=4:
        raise ValueError('allowed_cli_lane_workers_1_to_4')
    frozen=base.verify_runtime(root)
    extension=read_json(root/'scheduler_8/RUNTIME_EXTENSION.json')
    if sha256(__file__)!=extension['scheduler_sha256']:
        raise ValueError('scheduler_snapshot_changed')
    stopping=threading.Event()
    def pause(signum, frame):
        stopping.set()
    for signum in [signal.SIGTERM,signal.SIGINT,signal.SIGUSR1]:
        signal.signal(signum,pause)
    directory=root/'models'/lane
    with locked(directory/'worker.lock'):
        started=time.time()
        state=dict(status='running',pid=os.getpid(),lane=lane,workers=workers,
            selected_samples=360,started_at=started,
            scheduler='parallel-prompt-screening-v1',
            scheduler_sha256=extension['scheduler_sha256'],
            input_sha256=frozen['input_sha256'],protocol_sha256=frozen['protocol_sha256'],
            judge_code_sha256=frozen['code_sha256'],
            identity_policy='unchanged_frozen_codex_cli_turn_context',
            successful_calls_reused=True)
        atomic_json(directory/'execution.json',state)
        try:
            for pass_number in range(1,max_passes+1):
                pending=[row for row in base.rows(root)
                         if base.sample_results(root,lane,row)['execution']!='succeeded']
                if not pending or stopping.is_set():break
                state.update(pass_number=pass_number,pending_samples=len(pending))
                atomic_json(directory/'execution.json',state)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures={pool.submit(process_sample,root,lane,row,stopping):row for row in pending}
                    for future in as_completed(futures):
                        future.result()
                        summary=base.report(root,lane)
                        state.update(completed=summary['completed'],
                            status='draining' if stopping.is_set() else 'running',
                            updated_at=time.time())
                        atomic_json(directory/'execution.json',state)
                        print(f"{lane} {summary['completed']}/360 pass={pass_number} workers={workers}",flush=True)
            summary=base.report(root,lane)
            state.update(status='paused' if stopping.is_set() else
                         ('completed' if summary['complete'] else 'partial'),
                         completed=summary['completed'],finished_at=time.time())
            atomic_json(directory/'execution.json',state)
            if not stopping.is_set():
                verification=base.verify(root,lane)
                state['verification_passed']=verification['passed']
                atomic_json(directory/'execution.json',state)
            return state
        except BaseException as exc:
            state.update(status='interrupted',error=type(exc).__name__,updated_at=time.time())
            atomic_json(directory/'execution.json',state)
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--lane',choices=['terra','luna'],required=True)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    schedule(args.root,args.lane,args.workers)

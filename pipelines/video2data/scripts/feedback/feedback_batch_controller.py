"""独立批次后台执行与页面刷新。成功检查不重跑，失败最多再试两轮。

入口凭据只从环境传入；此程序不接受 Key 参数、不保存环境、不记录原异常文本。
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import time
import threading

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "pipelines"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from video2data.common.storage.local import atomic_json, locked
from video2data.workflows.web_video_to_dataset import visual_criteria as workflow
from video2data.tasks.evaluation.dataset_statistics.feedback_review import build


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--human-html',required=True);p.add_argument('--history',required=True)
    p.add_argument('--qwen',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=16)
    a=p.parse_args();root=Path(a.root).resolve(); stop=threading.Event()
    def refresh():
        return build(a.human_html,a.history,a.qwen,a.output,root)
    def refresher():
        while not stop.wait(45):
            try: refresh()
            except Exception as exc: atomic_json(root/'page_refresh_error.json',dict(error=type(exc).__name__))
    with locked(root/'.controller.lock'):
        worker=threading.Thread(target=refresher,daemon=True);worker.start()
        try:
            for attempt in range(3):
                atomic_json(root/'controller_state.json',dict(status='running',attempt=attempt+1,workers=a.workers if not attempt else min(a.workers,8)))
                result=workflow.run(root,a.workers if not attempt else min(a.workers,8));refresh()
                if result['status'] in {'complete','already_complete'}: break
                if result['status']=='blocked': break
                time.sleep(5)
            verification=workflow.verify(root)
            # 血缘交付单独核验，不能用文件校验冒充已回查。
            from video2data.common.lineage.client import Outbox
            cfg=workflow.read_json(root/'input.json')
            try: delivery=Outbox(root/'outbox',cfg['settings']['lineage_endpoint']).drain()
            except Exception as exc: delivery=dict(error=type(exc).__name__)
            atomic_json(root/'lineage_delivery.json',delivery)
            atomic_json(root/'controller_state.json',dict(status='checks_complete' if verification['passed'] else 'partial',
                        model_processing=result,verification=verification,lineage_delivery=delivery,
                        semantic_accuracy_verified=False))
        except Exception as exc:
            atomic_json(root/'controller_state.json',dict(status='failed',error=type(exc).__name__))
        finally:
            stop.set();worker.join(timeout=60);refresh()

if __name__=='__main__': main()

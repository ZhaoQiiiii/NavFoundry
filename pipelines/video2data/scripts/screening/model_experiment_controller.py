"""运行独立模型实验：不覆盖历史页面，只重试失败项，凭据仅在环境中。

启动方式见 handbook/QWEN35_4B_SCREENING.md。全量检验通过也不等于人工准确率。
"""
import argparse
import getpass
import os
from pathlib import Path
import threading
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "pipelines"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from video2data.common.storage.local import atomic_json, locked
from video2data.workflows.web_video_to_dataset import visual_criteria as workflow
from video2data.tasks.evaluation.dataset_statistics.model_experiment import export


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','viewer','human-html']: p.add_argument('--'+name,required=True)
    p.add_argument('--workers',type=int,default=16);p.add_argument('--ask-key',action='store_true')
    a=p.parse_args();root=Path(a.root).resolve()
    if a.ask_key and not os.environ.get('PIPELINE_MODEL_API_KEY'):
        os.environ['PIPELINE_MODEL_API_KEY']=getpass.getpass('模型 API Key（不回显、不保存）: ')
    stop=threading.Event()
    def refresh():
        try: export(root,a.viewer,a.human_html)
        except Exception as exc: atomic_json(root/'page_refresh_error.json',dict(error=type(exc).__name__))
    def background():
        while not stop.wait(30): refresh()
    with locked(root/'.controller.lock'):
        thread=threading.Thread(target=background,daemon=True);thread.start()
        try:
            for attempt in range(3):
                workers=a.workers if attempt==0 else min(a.workers,8)
                atomic_json(root/'controller_state.json',dict(status='running',attempt=attempt+1,workers=workers,pid=os.getpid()))
                result=workflow.run(root,workers);refresh()
                if result['status'] in {'complete','already_complete','blocked'}: break
            verification=workflow.verify(root)
            from video2data.common.lineage.client import Outbox
            cfg=workflow.read_json(root/'input.json')
            try: delivery=Outbox(root/'outbox',cfg['settings']['lineage_endpoint']).drain()
            except Exception as exc: delivery=dict(error=type(exc).__name__)
            atomic_json(root/'lineage_delivery.json',delivery)
            atomic_json(root/'controller_state.json',dict(status='checks_complete' if verification['passed'] else 'partial',
                        verification=verification,model_processing=result,lineage_delivery=delivery,semantic_accuracy_verified=False))
        except Exception as exc:
            atomic_json(root/'controller_state.json',dict(status='failed',error=type(exc).__name__))
        finally:
            stop.set();thread.join(timeout=45);refresh()


if __name__=='__main__':main()

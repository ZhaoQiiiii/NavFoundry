"""One real frame smoke-test; isolated evidence, not a pipeline success record."""
import argparse
from pathlib import Path
import cv2
from video2data.common.storage.local import read_json, atomic_json
from .gpu_runtime import qwen_service
from video2data.tasks.annotation.vlm_caption.vlm_client import VLMClient


def smoke(config, folder):
    cfg = read_json(config); folder=Path(folder); folder.mkdir(parents=True, exist_ok=True)
    # Explicit runtime selection; no cloud fallback.
    cfg["qwen"]["python"]="/diff/miniconda3/envs/vllm-demo-zm-h20/bin/python"
    cfg["qwen"]["backend"]="vllm"
    cap=cv2.VideoCapture(cfg["inputs"][0]["path"]); ok, frame=cap.read(); cap.release()
    if not ok: raise ValueError("smoke_frame_unreadable")
    image=folder/"frame.jpg"; cv2.imwrite(str(image),frame)
    class Client(VLMClient):
        def _post(self,payload):
            payload["chat_template_kwargs"]={"enable_thinking":False}
            data=super()._post(payload); atomic_json(folder/"response.json",data); return data
    with qwen_service(cfg["qwen"],folder):
        client=Client(cfg["qwen"]["endpoint"],cfg["qwen"]["model"],timeout=300,max_retries=1,max_tokens=150)
        client._session().trust_env=False
        result=client.call_vlm("只描述图片中能看到的内容，使用中文，不推断看不到的内容。","简短描述这个画面。",frame_paths=[image])
        print(result,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("config");p.add_argument("folder");a=p.parse_args();smoke(a.config,a.folder)

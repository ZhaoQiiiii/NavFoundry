"""Official ViPE pose_only invocation on an existing real segment, isolated from releases."""
from pathlib import Path
import os
import subprocess
import sys
from video2data.common.storage.local import read_json, atomic_json, sha256

BASE=Path("/home/ubuntu/miles-video-curation-v1/gpu")


def main():
    root=Path("/diff/workspace/miles-video-curation-v1/runs/20f63b71-5467-443e-859c-d00dabad3f01")
    row=next(r for r in read_json(root/"results.json") if r["sample_id"].startswith("bypassing"))
    segment=row["segments"]["segments"][0]
    video=root/row["segments"]["artifact_dir"]/segment["media"]
    output=BASE/"vipe-smoke";output.mkdir(exist_ok=True)
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0",OMP_NUM_THREADS="4",HF_HOME=str(BASE/"cache/hf"),
        TORCH_HOME=str(BASE/"cache/torch"),HF_ENDPOINT="https://hf-mirror.com",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    for k in ("HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","http_proxy","https_proxy","all_proxy"):env.pop(k,None)
    command=[str(BASE/"vipe-venv/bin/python"),str(Path(__file__).with_name("vipe_entry.py")),
        "infer",str(video),"-p","pose_only","-o",str(output)]
    atomic_json(output/"input.json",dict(command=command,source_sha256=row["source"]["sha256"],segment=segment))
    with (output/"process.log").open("ab") as log:
        p=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
    print("ViPE smoke exit",p.returncode,flush=True)
    if p.returncode:sys.exit(p.returncode)
    files=[dict(path=str(p.resolve()),sha256=sha256(p),size=p.stat().st_size) for p in sorted((BASE/"cache").rglob("*"))
           if p.is_file() and not p.name.endswith((".lock",".part",".receipt.json"))]
    atomic_json(BASE/"vipe-weights.json",dict(commit="8c9f36144e08d8f8c8cf60d20ad70c100d9cff07",files=files,
        missing_optional_dependency="gtsam-develop only required by pose_only_long; not used", optional_flash_attention=False))


if __name__=="__main__":main()

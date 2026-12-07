"""Freeze existing local weights and prepare the bounded H20 configuration."""
import argparse
from pathlib import Path
from video2data.common.storage.local import read_json,atomic_json,sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--home',required=True);p.add_argument('--csv',required=True)
    p.add_argument('--config-only',action='store_true',help='Text planning may proceed while weight hashing runs separately.')
    args=p.parse_args();home=Path(args.home);root=Path('/diff/workspace/miles-navgen-poc-v1')
    base='/home/ubuntu/miles-video-curation-v1/gpu/config.json';curation=read_json(base)
    model=Path('/diff/models/MiniMax-H3/FL2VA')
    lora=Path('/diff/models/MiniMax-H3-Turbo/lightx2v/minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors')
    lock=home/'minimax-weights.json'
    if not lock.exists() and not args.config_only:
        files=[]
        for path in sorted(model.rglob('*'))+[lora]:
            if not path.is_file():continue
            print('hashing',path,flush=True)
            files.append(dict(path=str(path),sha256=sha256(path),size=path.stat().st_size))
        atomic_json(lock,dict(model=str(model),files=files))
    config=dict(root=str(root),namespace='wfzf_navgen_six_v1_20261022',
        source_csv=str(Path(args.csv).resolve()),source_csv_sha256=sha256(args.csv),
        vendor_cache=str(home/'vendor'),cpu_python='/home/ubuntu/miles-video-curation-v1/venv/bin/python',
        curation_base_config=base,lineage_endpoint=curation['lineage_endpoint'],qwen=curation['qwen'],
        minimax=dict(python=str(home/'minimax-env/bin/python'),port=18128,gpus=[0,1],model=str(model),lora=str(lora),
                     weights_manifest=str(lock),quality_debug_root=str(root/'generation/runtime-evidence')),
        video=dict(width=832,height=480,fps=24,denoise_steps=8,flow_shift=12,audio_flow_shift=3,
                   rope_enabled=False,poll_seconds=5,timeout=1800,max_wait=3600))
    target=home/'config.json'
    if target.exists() and read_json(target)!=config:raise ValueError('configuration_already_frozen')
    atomic_json(target,config)
    print(str(target),flush=True)


if __name__=='__main__':main()

"""Create a new isolated deployment config from an already verified local one."""
import argparse
import copy
from pathlib import Path
from video2data.common.storage.local import atomic_json, read_json, sha256
from .config import load_profile
from video2data.video_curation.workflow import validate_config


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--from-config", required=True)
    p.add_argument("--root",required=True)
    p.add_argument("--config-dir",required=True)
    p.add_argument("--namespace",required=True)
    p.add_argument("--qwen-port",type=int,default=18124)
    a=p.parse_args()
    c=copy.deepcopy(read_json(a.from_config))
    c.update(root=str(Path(a.root).resolve()),namespace=a.namespace,gpu_enabled=True)
    if c.get("upstream"):
        raise ValueError("upstream_namespace_is_immutable_use_a_generation_handoff_profile")
    c["qwen"].update(port=a.qwen_port,endpoint=f"http://127.0.0.1:{a.qwen_port}/v1/chat/completions")
    validate_config(c)
    for source in c["inputs"]:
        for record in [source]+source.get("sidecars",[]):
            if sha256(record["path"])!=record["sha256"]:
                raise ValueError("source_hash_changed")
    directory=Path(a.config_dir)
    if (directory/"runtime.local.json").exists():
        raise ValueError("refuse_to_replace_existing_runtime_config")
    atomic_json(directory/"runtime.local.json",c)
    atomic_json(directory/"video.profile.json",dict(schema_version="workflow-profile-1",
        workflow="video_to_review",runtime_config="runtime.local.json"))
    load_profile(directory/"video.profile.json")
    print(str(directory/"video.profile.json"))


if __name__=="__main__":main()

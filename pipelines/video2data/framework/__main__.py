"""One entry point, versioned profiles, existing branch-specific implementations."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from video2data.common.storage.local import read_json
from .config import (
    FAMILIES,
    describe,
    freeze_runtime,
    frozen_runtime_path,
    load_profile,
    load_project_profile,
    materialize_video_inputs,
)
from video2data.tasks.registry import REGISTRY


def main(argv=None):
    p = argparse.ArgumentParser(description="统一数据管线；配置计划与实际运行证据分开")
    p.add_argument("action", choices=["operators", "plan", "inspect", "run", "resume", "verify", "trace",
        "review", "publish", "lineage", "replay-lineage", "serve", "prepare", "text", "generate", "curate", "init", "stages", "step", "result"])
    source = p.add_mutually_exclusive_group()
    source.add_argument("--profile")
    source.add_argument("--config")
    p.add_argument("--workflow", choices=sorted(FAMILIES))
    p.add_argument("--run-id")
    p.add_argument("--sample-id")
    p.add_argument("--frame", type=int)
    p.add_argument("--decision", choices=["keep", "reject", "pending"])
    p.add_argument("--reviewer")
    p.add_argument("--comment")
    p.add_argument("--port", type=int)
    p.add_argument("--stop-after")
    p.add_argument("--stage")
    p.add_argument("--require-complete", action="store_true", help="视频实跑必须通过完整模型、文件和血缘验收，否则返回非零")
    args = p.parse_args(argv)
    if args.action == "operators":
        print(json.dumps(REGISTRY.describe(), ensure_ascii=False, indent=2))
        return 0
    if args.config:
        if not args.workflow:
            p.error("--workflow required with --config")
        profile, runtime = load_project_profile(args.config, args.workflow)
        path = None
    elif args.profile:
        if args.workflow:
            p.error("--workflow requires --config")
        profile, path, runtime = load_profile(args.profile)
    else:
        p.error("--profile or --config required")
    family = profile["workflow"]
    if args.require_complete and (family != "video_to_review" or args.action not in {"run", "resume", "verify"} or args.stop_after):
        p.error("--require-complete requires a full video run, resume or verify")
    if args.action == "plan":
        print(json.dumps(describe(profile, runtime), ensure_ascii=False, indent=2))
        return 0
    if args.action == "resume" and not args.run_id:
        p.error("resume requires explicit --run-id")
    allowed = {
        "video_to_review": {"init","stages","step","result","inspect","run","resume","verify","trace","review","publish","lineage","replay-lineage","serve"},
        "generated_video_to_review": {"prepare","text","generate","curate","run","resume","verify","replay-lineage"},
        "mine_rosbag_to_review": {"inspect","run","resume","verify","lineage","replay-lineage"},
    }
    if args.action not in allowed[family]:
        p.error("action not supported by this workflow")
    if path is None:
        frozen = frozen_runtime_path(runtime, args.workflow)
        if args.action == "resume" and frozen.exists():
            path = frozen
        else:
            if args.workflow == "video_to_review":
                runtime = materialize_video_inputs(args.config, runtime)
            path = freeze_runtime(runtime, args.workflow)
    # Existing video/generation branches freeze JSON configs; reject ambiguous YAML here.
    if family != "mine_rosbag_to_review":
        read_json(path)
    command = [sys.executable, "-m", FAMILIES[family], args.action, "--config", str(path)]
    for key in ("run_id","sample_id","frame","decision","reviewer","comment","port","stop_after","stage"):
        value = getattr(args,key)
        if value is not None:
            command += ["--"+key.replace("_","-"), str(value)]
    code = subprocess.run(command, check=False).returncode
    if code == 0 and args.require_complete:
        rid = args.run_id or read_json(Path(runtime["root"])/"latest.json")["run_id"]
        if family == "video_to_review":
            run_dir = Path(runtime["root"])/"runs"/rid
            identity_path = run_dir/"identity.json"
            if identity_path.is_file() \
                    and read_json(identity_path).get("publication_mode") == "sequence":
                from video2data.workflows.web_video_to_dataset.dataset_bundle import _rows_from_run
                from video2data.workflows.web_video_to_dataset.workflow import sequence_run_verification
                verification = sequence_run_verification(
                    run_dir, _rows_from_run(run_dir),
                    read_json(run_dir/"config.json"))
                return 0 if verification.get("processing_complete") is True else 2
        from video2data.video_curation.workflow import verify
        return 0 if verify(runtime["root"],rid,live=True)["full_plan_complete"] else 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())

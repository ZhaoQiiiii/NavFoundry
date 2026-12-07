import argparse
import json
from pathlib import Path

from video2data.common.lineage.client import Outbox
from video2data.common.storage.local import atomic_json, read_json
from .workflow import Workflow, publish, review, trace, verify


def main():
    p = argparse.ArgumentParser(description="视频复核管线；默认不调用 GPU")
    p.add_argument("action", choices=["inspect", "run", "resume", "rescreen", "review", "publish", "verify", "trace", "lineage", "replay-lineage", "serve", "serve-generation"])
    p.add_argument("--config", required=True)
    p.add_argument("--run-id")
    p.add_argument("--source-run-id")
    p.add_argument("--inspection-json")
    p.add_argument("--sample-id")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--decision", choices=["keep", "reject", "pending"])
    p.add_argument("--reviewer")
    p.add_argument("--comment", default="")
    p.add_argument("--port", type=int, default=18113)
    p.add_argument("--stop-after", help="隔离恢复测试用；不终结该 Run")
    args = p.parse_args()
    config = read_json(args.config)
    root = Path(config["root"])
    if args.action=='serve-generation':
        from .server import serve_generation
        serve_generation(root,args.port)
        return
    run = args.run_id
    if not run and args.action not in {"inspect", "run", "rescreen"}:
        run = read_json(root / "latest.json")["run_id"]
    if args.action == "inspect":
        from video2data.common.storage.local import sha256
        output = dict(gpu_enabled=config["gpu_enabled"], inputs=[dict(sample_id=r["sample_id"],
            exists=Path(r["path"]).is_file(), hash_matches=sha256(r["path"])==r["sha256"]) for r in config["inputs"]])
    elif args.action == "rescreen":
        if not args.source_run_id:p.error("rescreen requires --source-run-id")
        from .rescreen import rescreen
        output = rescreen(config,args.source_run_id,run,args.inspection_json)
    elif args.action in {"run", "resume"}:
        output = Workflow(config, run).execute(args.stop_after)
    elif args.action in {"verify", "lineage"}:
        output = verify(root, run, live=True)
    elif args.action == "trace":
        output = trace(root,run,args.sample_id,args.frame)
    elif args.action == "review":
        output = review(root,run,args.sample_id,args.decision,args.reviewer,args.comment)
    elif args.action == "publish":
        from .workflow import publish_revision
        output = publish_revision(root,run)
    elif args.action == "replay-lineage":
        output = Outbox(root/"runs"/run/"outbox",config["lineage_endpoint"]).drain(attempts=1)
    elif args.action == "serve":
        from .server import serve
        serve(root,run,args.port)
        return
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()

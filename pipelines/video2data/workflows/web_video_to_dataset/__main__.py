import argparse
import contextlib
import json
import logging
import sys
from pathlib import Path

from video2data.common.lineage.client import Outbox
from video2data.common.storage.local import read_json
from .workflow import Workflow, review, trace, verify


@contextlib.contextmanager
def diagnostics_to_stderr():
    """Keep stdout as one JSON document, including third-party operator logs."""
    loggers=[logging.getLogger()]+[l for l in logging.Logger.manager.loggerDict.values() if isinstance(l,logging.Logger)]
    handlers={h for logger in loggers for h in logger.handlers
              if isinstance(h,logging.StreamHandler) and h.stream is sys.stdout}
    original=sys.stdout
    for handler in handlers:handler.setStream(sys.stderr)
    try:
        with contextlib.redirect_stdout(sys.stderr):yield
    finally:
        for handler in handlers:handler.setStream(original)


def main(argv=None):
    p = argparse.ArgumentParser(description="视频复核管线；默认不调用 GPU")
    p.add_argument("action", choices=["init", "stages", "step", "result", "inspect", "run", "resume", "rescreen", "review", "publish", "verify", "trace", "lineage", "replay-lineage", "serve", "serve-generation"])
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
    p.add_argument("--stage", help="单阶段名称；annotation / trajectory / segmentation 为友好别名")
    args = p.parse_args(argv)
    if args.action in {'stages','step','result'} and not args.run_id:
        p.error('manual actions require explicit --run-id')
    if args.action in {'step','result'} and not args.stage:
        p.error('step/result require --stage')
    if args.action in {'init','stages','step','result'} and args.stop_after:
        p.error('manual actions cannot use --stop-after')
    config = read_json(args.config)
    root = Path(config["root"])
    if args.action in {'init','stages','step','result'}:
        from . import manual
        try:
            with diagnostics_to_stderr():
                if args.action=='init': output=manual.initialize(config,args.run_id)
                elif args.action=='stages': output=manual.status(root,args.run_id)
                elif args.action=='step': output=manual.step(config,args.run_id,args.stage)
                else: output=manual.result(root,args.run_id,args.stage,args.sample_id)
        except (ValueError,RuntimeError,FileNotFoundError) as exc:
            import re
            reason=str(exc) if re.fullmatch(r'[a-z_]{1,120}',str(exc)) else type(exc).__name__
            print(json.dumps(dict(execution='blocked',error=reason,run_id=args.run_id,stage=args.stage),ensure_ascii=False))
            return 2
        print(json.dumps(output,ensure_ascii=False,indent=2))
        return 2 if output.get('execution') in {'partial','blocked','failed'} else 0
    if args.action=='serve-generation':
        from video2data.web.backend.server import serve_generation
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
        output = Workflow(config, run, publish_legacy=False).execute(args.stop_after)
    elif args.action in {"verify", "lineage"}:
        run_dir = root/"runs"/run
        identity_path = run_dir/"identity.json"
        if args.action == "verify" and identity_path.is_file() \
                and read_json(identity_path).get("publication_mode") == "sequence":
            from video2data.workflows.web_video_to_dataset.dataset_bundle import _rows_from_run
            from .workflow import sequence_run_verification
            output = sequence_run_verification(
                run_dir, _rows_from_run(run_dir),
                read_json(run_dir/"config.json"))
        else:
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
        from video2data.web.backend.server import serve
        serve(root,run,args.port)
        return
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    raise SystemExit(main())

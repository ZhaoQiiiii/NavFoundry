import argparse
import json
from pathlib import Path
from video2data.common.lineage.client import clean_error
from video2data.unified import load_config, prepare_plan, run_suite, verify_suite


def main():
    p = argparse.ArgumentParser(description="Dispatch existing small workflows; no download, training or TOS")
    p.add_argument("command", choices=["plan", "run", "verify"])
    p.add_argument("--config", required=True)
    p.add_argument("--only", nargs="+")
    p.add_argument("--run-id")
    args = p.parse_args()
    try:
        config = load_config(args.config)
        if args.command == "verify":
            if not args.run_id: p.error("verify requires --run-id")
            result = verify_suite(config["root"], args.run_id)
        else:
            plan = prepare_plan(config, Path(args.config).resolve().parent, args.only)
            result = ({**plan, "branches": [{k: v for k, v in row.items() if k not in {"config", "source_paths"}} |
                       {"source_file_count": len(row["source_paths"])} for row in plan["branches"]]}
                      if args.command == "plan" else run_suite(plan))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("passed", True) else 2
    except Exception as exc:
        print(json.dumps({"passed": False, "error": clean_error(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

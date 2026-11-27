import argparse
import json
from pathlib import Path
import yaml
from drone_pipeline.multisource.workflow import PublicMediaWorkflow
from drone_pipeline.multisource.operators import verify_export


def main():
    parser = argparse.ArgumentParser(description="Source-specific small-data workflow validation")
    parser.add_argument("command", choices=["run", "verify"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    if args.command == "run":
        result = PublicMediaWorkflow(config).run()
    else:
        if not args.run_id:
            parser.error("verify requires --run-id")
        import uuid
        result = verify_export(Path(config["root"]) / "published" / str(uuid.UUID(args.run_id)))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())

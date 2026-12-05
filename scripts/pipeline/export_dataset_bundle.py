"""候选包工具：整理已有冻结结果（export）或独立验包（verify）。

export 只读取父包与派生目录，不调用 Workflow、ViPE、VLM 或 Marquez；
stdout 输出单个 JSON，失败返回非零。
"""
import argparse
import json
from pathlib import Path

from drone_pipeline.tasks.conversion.dataset_export.candidate_bundle import (
    export_candidate_bundle,
)
from drone_pipeline.tasks.evaluation.manifest_validate.candidate_bundle import (
    verify_candidate_bundle,
)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export or verify a standard candidate dataset bundle.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("--review-dir", required=True)
    export_parser.add_argument("--derived-dir", required=True)
    export_parser.add_argument("--output-root", required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--bundle-dir", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            result = export_candidate_bundle(Path(args.review_dir),
                                             Path(args.derived_dir),
                                             Path(args.output_root))
            print(json.dumps(result, ensure_ascii=False, default=str))
            return 0 if result.get("ok") else 1
        result = verify_candidate_bundle(Path(args.bundle_dir))
        print(json.dumps(result, ensure_ascii=False, default=str))
        return 0 if result.get("passed") else 1
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

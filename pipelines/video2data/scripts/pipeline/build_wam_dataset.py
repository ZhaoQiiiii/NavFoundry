"""WAM/VLA 派生入口：build 候选、annotate 指令、export 审核后导出。"""
import argparse
import json
from pathlib import Path

from video2data.common.storage.local import read_json, sha256
from video2data.tasks.conversion.dataset_export.wam_dataset import build_wam_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build, annotate or export derived WAM/VLA data.")
    parser.add_argument("--review-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--action", required=True, choices=["build", "annotate", "export"])
    parser.add_argument("--derivation-id")
    parser.add_argument("--reviews")
    parser.add_argument("--require-eligible", action="store_true")
    args = parser.parse_args(argv)
    if args.action in {"annotate", "export"} and not args.derivation_id:
        parser.error("--derivation-id is required for annotate/export")
    if args.require_eligible and args.action != "export":
        parser.error("--require-eligible is only valid for export")
    if args.reviews and args.action != "export":
        parser.error("--reviews is only valid for export")
    try:
        config = read_json(args.config)
        config["action"] = args.action
        if args.derivation_id:
            config["derivation_id"] = args.derivation_id
        if args.reviews:
            payload = json.loads(Path(args.reviews).read_text(encoding="utf-8"))
            config["reviews"] = payload.get("reviews") if isinstance(payload, dict) else payload
            config["reviews_sha256"] = sha256(args.reviews)
        result = build_wam_dataset(Path(args.review_dir), config, Path(args.output_root),
                                   args.require_eligible)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())

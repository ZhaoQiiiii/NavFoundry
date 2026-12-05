"""推荐端到端入口：清洗/发布 → WAM/VLA 派生 → 标准候选包导出。"""
import argparse
import json
from pathlib import Path

from common.storage.local import read_json
from drone_pipeline.workflows.web_video_to_dataset.dataset_bundle import (
    prepare_video_dataset_bundle,
)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the video dataset pipeline and export a candidate bundle.")
    parser.add_argument("--runtime-config", required=True)
    parser.add_argument("--derivation-config", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args(argv)
    try:
        result = prepare_video_dataset_bundle(read_json(args.runtime_config),
                                              read_json(args.derivation_config),
                                              Path(args.output_root))
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

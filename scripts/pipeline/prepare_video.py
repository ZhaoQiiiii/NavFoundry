"""准备仅视频运行的 runtime 配置；随后复用现有 run/step 入口。"""
import argparse
import json
from pathlib import Path

from drone_pipeline.configs.sections import (
    load_video_source_kind,
    load_video_template,
)
from drone_pipeline.tasks.acquisition.web_video_ingest.video_input import (
    prepare_video_input,
    write_input_config,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare a video-only runtime configuration.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--source-kind", choices=["real", "generated", "unknown"])
    parser.add_argument("--reference")
    args = parser.parse_args(argv)
    try:
        template = load_video_template(args.template)
        config = prepare_video_input(Path(args.video), template, Path(args.work_root),
                                     source_kind=(args.source_kind
                                                  or load_video_source_kind(args.template)),
                                     reference=args.reference)
        output = write_input_config(config, Path(args.work_root))
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps({"config": str(output), "sample_id": config["inputs"][0]["sample_id"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

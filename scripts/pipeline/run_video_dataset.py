"""推荐端到端入口：旧候选包流程，或 managed 训练/报告/复核包。"""
import argparse
import json
from pathlib import Path

from common.storage.local import read_json
from drone_pipeline.workflows.web_video_to_dataset.dataset_bundle import (
    MANAGED_PROFILE,
    managed_exit_code,
    prepare_managed_dataset,
    prepare_video_dataset_bundle,
)


def review_resources():
    from web.backend.resources import asset_path, page_path
    return {"review/index.html": page_path("dataset_review.html"),
            "review/assets/dataset_review.js": asset_path("dataset_review.js"),
            "review/assets/dataset_review.css": asset_path("dataset_review.css")}


def build_managed_runtime_config(template, args):
    from drone_pipeline.tasks.acquisition.web_video_ingest.video_input import (
        collect_video_inputs,
        input_videos,
    )
    if args.video and args.input_dir:
        raise ValueError("video_and_input_dir_are_mutually_exclusive")
    videos = [Path(video) for video in args.video or []]
    if args.input_dir:
        videos.extend(input_videos(args.input_dir))
    if not videos:
        raise ValueError("managed_profile_requires_video_input")
    if not args.work_root:
        raise ValueError("work_root_required")
    return collect_video_inputs(videos, template, Path(args.work_root))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the video dataset pipeline and export a package.")
    parser.add_argument("--runtime-config", required=True)
    parser.add_argument("--derivation-config")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--output-profile", default="candidate-bundle")
    parser.add_argument("--export-config")
    parser.add_argument("--work-root")
    parser.add_argument("--video", action="append", default=[])
    parser.add_argument("--input-dir")
    args = parser.parse_args(argv)
    try:
        runtime_config = read_json(args.runtime_config)
        if args.output_profile not in {MANAGED_PROFILE, "candidate-bundle"}:
            raise ValueError("unknown_output_profile")
        if args.output_profile == MANAGED_PROFILE:
            if not args.export_config:
                raise ValueError("export_config_required")
            if bool(args.video) == bool(args.input_dir):
                raise ValueError("video_and_input_dir_are_mutually_exclusive")
            export_config = read_json(args.export_config)
            config = build_managed_runtime_config(runtime_config, args)
            result = prepare_managed_dataset(
                config, export_config, Path(args.output_root), review_resources())
            print(json.dumps(result, ensure_ascii=False, default=str))
            return managed_exit_code(result)
        if not args.derivation_config:
            raise ValueError("derivation_config_required")
        result = prepare_video_dataset_bundle(
            runtime_config, read_json(args.derivation_config),
            Path(args.output_root))
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

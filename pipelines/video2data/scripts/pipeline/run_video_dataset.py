"""推荐端到端入口：旧候选包流程，或 managed 训练/报告/复核包。"""
import argparse
import json
from pathlib import Path

from video2data.configs.run_config import (
    export_config,
    load_run_config_with_sources,
    read_config,
    run_paths,
    runtime_template,
    write_resolved_config,
)
from video2data.tasks.acquisition.web_video_ingest.video_input import (
    collect_video_inputs,
    input_videos,
)
from video2data.tasks.alignment.camera_pose_estimate.prediction_contract import (
    MANAGED_PROFILES,
)
from video2data.workflows.web_video_to_dataset.dataset_bundle import (
    apply_managed_vipe_defaults,
    managed_exit_code,
    prepare_managed_dataset,
    prepare_video_dataset_bundle,
)


def review_resources():
    from video2data.web.backend.resources import asset_path, page_path
    return {"index_template": page_path("dataset_index.html"),
            "review_template": page_path("dataset_review.html"),
            "assets": {
                "dataset_index.js": asset_path("dataset_index.js"),
                "dataset_review.js": asset_path("dataset_review.js"),
                "dataset_review.css": asset_path("dataset_review.css"),
            }}


def build_managed_runtime_config(template, args):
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


def apply_cli_overrides(config, args):
    run = config["run"]
    if args.video:
        run["video"] = list(args.video)
        run.pop("input_dir", None)
    elif args.input_dir:
        run["input_dir"] = args.input_dir
        run.pop("video", None)
    if args.work_root:
        run["work_root"] = args.work_root
    if args.output_root:
        run["output_root"] = args.output_root
    return run


def select_videos(run):
    if "video" in run:
        return [Path(video) for video in run["video"]]
    if "input_dir" in run:
        return input_videos(run["input_dir"])
    raise ValueError("managed_profile_requires_video_input")


def run_from_config(args):
    config, sources = load_run_config_with_sources(
        args.config, args.config_overlays)
    if (args.output_profile is not None
            and args.output_profile != config["profile"]
            and {args.output_profile, config["profile"]} - MANAGED_PROFILES):
        raise ValueError("output_profile_conflict")
    run = apply_cli_overrides(config, args)
    paths = run_paths(config)
    videos = select_videos(run)
    config = apply_managed_vipe_defaults(config)
    template = runtime_template(config)
    runtime = collect_video_inputs(videos, template, paths["work_root"])
    export = export_config(config)
    write_resolved_config(config, sources, paths["work_root"])
    return prepare_managed_dataset(
        runtime, export, paths["output_root"], review_resources())


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the video dataset pipeline and export a package.")
    parser.add_argument("--runtime-config")
    parser.add_argument("--derivation-config")
    parser.add_argument("--output-root")
    parser.add_argument("--output-profile")
    parser.add_argument("--export-config")
    parser.add_argument("--work-root")
    parser.add_argument("--video", action="append", default=[])
    parser.add_argument("--input-dir")
    parser.add_argument("--config")
    parser.add_argument("--config-overlay", "--overlay", dest="config_overlays",
                        action="append", default=[])
    args = parser.parse_args(argv)
    try:
        if args.config and (args.runtime_config or args.export_config):
            raise ValueError("config_and_legacy_config_are_mutually_exclusive")
        if args.config:
            if args.video and args.input_dir:
                raise ValueError("video_and_input_dir_are_mutually_exclusive")
            result = run_from_config(args)
            print(json.dumps(result, ensure_ascii=False, default=str))
            return managed_exit_code(result)
        if not args.runtime_config:
            raise ValueError("config_or_runtime_config_required")
        runtime_config = read_config(args.runtime_config)
        output_profile = args.output_profile or "candidate-bundle"
        if output_profile not in MANAGED_PROFILES | {"candidate-bundle"}:
            raise ValueError("unknown_output_profile")
        if not args.output_root:
            raise ValueError("output_root_required")
        if output_profile in MANAGED_PROFILES:
            if not args.export_config:
                raise ValueError("export_config_required")
            if bool(args.video) == bool(args.input_dir):
                raise ValueError("video_and_input_dir_are_mutually_exclusive")
            export_policy = read_config(args.export_config)
            config = build_managed_runtime_config(runtime_config, args)
            result = prepare_managed_dataset(
                config, export_policy, Path(args.output_root), review_resources())
            print(json.dumps(result, ensure_ascii=False, default=str))
            return managed_exit_code(result)
        if not args.derivation_config:
            raise ValueError("derivation_config_required")
        result = prepare_video_dataset_bundle(
            runtime_config, read_config(args.derivation_config),
            Path(args.output_root))
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

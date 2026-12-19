"""推荐端到端入口：只保留统一 `--config` 的 managed dataset 路径。"""
import argparse
import json
from pathlib import Path

from video2data.core.runtime.run_config import (
    caption_config,
    export_config,
    load_run_config_with_sources,
    run_paths,
    runtime_template,
    write_resolved_config,
)
from video2data.core.stages.register.input import (
    collect_video_inputs,
    input_videos,
)
from video2data.core.runtime.dataset_bundle import (
    apply_managed_vipe_defaults,
    managed_exit_code,
    prepare_managed_dataset,
)
from video2data.core.runtime.per_video_caption import PerVideoCaptioner
from shared.sequence_caption import load_vlm_config

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"


def apply_cli_overrides(config, args):
    register = config.setdefault("register", {})
    if args.video_path:
        register["video"] = [args.video_path]
        register.pop("input_dir", None)
    elif args.videos_dir:
        register["input_dir"] = args.videos_dir
        register.pop("video", None)
    return register


def select_videos(register):
    if "video" in register:
        return [Path(video) for video in register["video"]]
    if "input_dir" in register:
        return input_videos(register["input_dir"])
    raise ValueError("managed_profile_requires_video_input")


def run_from_config(args):
    config, sources = load_run_config_with_sources(args.config)
    run = apply_cli_overrides(config, args)
    paths = run_paths(config)
    videos = select_videos(run)
    config = apply_managed_vipe_defaults(config)
    template = runtime_template(config)
    source_kind = run.get("source_kind", "unknown")
    export = export_config(config)
    caption_settings = caption_config(config)
    vlm_config = load_vlm_config(caption_settings["vlm_config"])
    captioner = PerVideoCaptioner(
        paths["output_root"], export, vlm_config,
        force=bool(caption_settings["force"]))
    runtime = collect_video_inputs(videos, template, paths["work_root"],
                                   source_kind=source_kind)
    config["caption"] = caption_settings
    write_resolved_config(config, sources, paths["work_root"])
    result = prepare_managed_dataset(
        runtime, export, paths["output_root"],
        per_video_captioner=captioner)
    if isinstance(result, dict) and result.get("ok") is True:
        dataset_dir = result.get("dataset_dir")
        if isinstance(dataset_dir, str) and dataset_dir:
            result["caption"] = captioner.finalize(result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the video dataset pipeline and export a package.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--video-path")
    parser.add_argument("--videos-dir")
    args = parser.parse_args(argv)
    try:
        if args.video_path and args.videos_dir:
            raise ValueError("video_path_and_videos_dir_are_mutually_exclusive")
        result = run_from_config(args)
        print(json.dumps(result, ensure_ascii=False, default=str))
        return managed_exit_code(result)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

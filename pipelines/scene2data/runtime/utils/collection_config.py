"""Validate NavFoundry collection configs and emit shell-safe variables."""

import copy
import math
import os
import re
import shlex

from config_loader import ConfigError, load_config_chain

PROFILE = "nav-foundry-collection"
TARGET_TYPES = ("point",)
DEFAULT_CAPTION_VLM_CONFIG = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "..", "..", "..", "..", ".envs", "caption_vlm.json"))

TOP_KEYS = {
    "profile", "container", "paths", "dataset",
    "preprocess", "collection", "batch", "task", "caption",
}
SECTION_KEYS = {
    "container": {"name", "image", "renderer_image", "visualization_mode"},
    "paths": {"datasets_dir", "data_output_dir"},
    "dataset": {"name", "target_scene", "target_type"},
    "preprocess": {"denoise"},
    "denoise": {"max_size", "min_opacity", "sor_neighbors", "sor_std_ratio"},
    "collection": {
        "max_scenes", "max_vel", "v_cmd_mps", "lidar_render_enabled",
        "record_color", "record_depth", "capture_fps",
        "depth_width", "depth_height", "gsplat_params",
        "mode", "scene_path", "dataset_path", "batch",
        "rviz", "assume_yes", "attach", "clean_tmp",
        "start_at", "stop_on_error", "dry_run",
    },
    "batch": {
        "batch_id", "concurrency", "gpu", "timeout", "close_partial",
    },
    "task": {"groups", "targets"},
    "caption": {"vlm_config", "force"},
}


def _section(config, name):
    value = config.get(name)
    if value is None:
        raise ConfigError("collection_config_missing: %s" % name)
    if not isinstance(value, dict):
        raise ConfigError("collection_config_type: %s 必须是映射" % name)
    return value


def _check_keys(mapping, section_name, prefix):
    allowed = TOP_KEYS if section_name == "top" else SECTION_KEYS[section_name]
    for key in mapping:
        if key not in allowed:
            dotted = "%s.%s" % (prefix, key) if prefix else str(key)
            raise ConfigError("collection_config_unknown_key: %s" % dotted)


def _text(mapping, key, path, allow_empty=False):
    value = mapping.get(key)
    if value is None:
        raise ConfigError("collection_config_missing: %s" % path)
    if not isinstance(value, str):
        raise ConfigError("collection_config_type: %s 必须是字符串" % path)
    if not allow_empty and not value.strip():
        raise ConfigError("collection_config_missing: %s" % path)
    return value


def _number(mapping, key, path):
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError("collection_config_type: %s 必须是数字" % path)
    return value


def _integer(mapping, key, path, minimum=0):
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError("collection_config_type: %s 必须是整数" % path)
    if value < minimum:
        raise ConfigError(
            "collection_config_range: %s 必须 >= %d" % (path, minimum))
    return value


def _boolean(mapping, key, path):
    value = mapping.get(key)
    if not isinstance(value, bool):
        raise ConfigError("collection_config_type: %s 必须是布尔值" % path)
    return value


def validate_config(config):
    """Reject unknown fields and invalid values; never reads the environment."""
    _check_keys(config, "top", "")
    if config.get("profile") != PROFILE:
        raise ConfigError(
            "collection_config_identity_invalid: profile 必须是 %s" % PROFILE)

    container = _section(config, "container")
    _check_keys(container, "container", "container")
    if container.get("visualization_mode") is False:
        container["visualization_mode"] = "off"
    elif container.get("visualization_mode") is True:
        container["visualization_mode"] = "local"
    _text(container, "name", "container.name")
    _text(container, "image", "container.image")
    _text(container, "renderer_image", "container.renderer_image")
    mode = _text(container, "visualization_mode", "container.visualization_mode")
    if mode not in ("local", "off"):
        raise ConfigError(
            "collection_config_invalid_visualization_mode: %s" % mode)

    paths = _section(config, "paths")
    _check_keys(paths, "paths", "paths")
    datasets_dir = _text(paths, "datasets_dir", "paths.datasets_dir")
    if not os.path.isabs(datasets_dir):
        raise ConfigError(
            "collection_config_datasets_dir_absolute: paths.datasets_dir "
            "必须是绝对路径: %s" % datasets_dir)
    _text(paths, "data_output_dir", "paths.data_output_dir", allow_empty=True)

    dataset = _section(config, "dataset")
    _check_keys(dataset, "dataset", "dataset")
    _text(dataset, "name", "dataset.name")
    _text(dataset, "target_scene", "dataset.target_scene", allow_empty=True)
    target_type = _text(dataset, "target_type", "dataset.target_type")
    if target_type not in TARGET_TYPES:
        raise ConfigError(
            "collection_config_invalid_target_type: %s（可选: %s）"
            % (target_type, ", ".join(TARGET_TYPES)))

    preprocess = _section(config, "preprocess")
    _check_keys(preprocess, "preprocess", "preprocess")
    denoise = preprocess.get("denoise")
    if not isinstance(denoise, dict):
        raise ConfigError(
            "collection_config_type: preprocess.denoise 必须是映射")
    _check_keys(denoise, "denoise", "preprocess.denoise")
    if _number(denoise, "max_size", "preprocess.denoise.max_size") <= 0:
        raise ConfigError(
            "collection_config_range: preprocess.denoise.max_size 必须 > 0")
    min_opacity = _number(
        denoise, "min_opacity", "preprocess.denoise.min_opacity")
    if not 0 <= min_opacity <= 1:
        raise ConfigError(
            "collection_config_range: preprocess.denoise.min_opacity 必须在 0..1")
    _integer(denoise, "sor_neighbors", "preprocess.denoise.sor_neighbors", 1)
    if _number(denoise, "sor_std_ratio", "preprocess.denoise.sor_std_ratio") <= 0:
        raise ConfigError(
            "collection_config_range: preprocess.denoise.sor_std_ratio 必须 > 0")

    collection = _section(config, "collection")
    _check_keys(collection, "collection", "collection")
    _integer(collection, "max_scenes", "collection.max_scenes", 0)
    max_vel = collection.get("max_vel", 3.0)
    if isinstance(max_vel, bool) or not isinstance(max_vel, (int, float)):
        raise ConfigError(
            "collection_config_type: collection.max_vel 必须是数字")
    if not math.isfinite(float(max_vel)) or float(max_vel) <= 0:
        raise ConfigError(
            "collection_config_range: collection.max_vel 必须 > 0")
    collection["max_vel"] = float(max_vel)
    _boolean(collection, "lidar_render_enabled",
             "collection.lidar_render_enabled")
    record_color = collection.get("record_color", True)
    if not isinstance(record_color, bool):
        raise ConfigError(
            "collection_config_type: collection.record_color 必须是布尔值")
    collection["record_color"] = record_color
    record_depth = collection.get("record_depth", True)
    if not isinstance(record_depth, bool):
        raise ConfigError(
            "collection_config_type: collection.record_depth 必须是布尔值")
    collection["record_depth"] = record_depth
    if not record_color and not record_depth:
        raise ConfigError(
            "collection_config_capture_disabled: "
            "collection.record_color 和 collection.record_depth 不能同时为 false")
    if not record_depth:
        raise ConfigError(
            "collection_config_depth_required: collection.record_depth 必须为 "
            "true；深度是必需数据")
    capture_fps = collection.get("capture_fps", 30)
    if isinstance(capture_fps, bool) or not isinstance(capture_fps, int):
        raise ConfigError(
            "collection_config_type: collection.capture_fps 必须是整数")
    if capture_fps != 30:
        raise ConfigError(
            "collection_config_range: collection.capture_fps 仅支持 30")
    collection["capture_fps"] = capture_fps
    for key, default in (("depth_width", 640), ("depth_height", 480)):
        collection.setdefault(key, default)
        _integer(collection, key, "collection.%s" % key, 1)
    gsplat_params = collection.get("gsplat_params", "")
    if not isinstance(gsplat_params, str):
        raise ConfigError(
            "collection_config_type: collection.gsplat_params 必须是字符串")
    collection["gsplat_params"] = gsplat_params
    validate_v_cmd(collection)
    mode = collection.get("mode", "scene")
    if mode not in ("scene", "dataset"):
        raise ConfigError(
            "collection_config_invalid_mode: collection.mode 仅支持 scene 或 dataset")
    collection["mode"] = mode
    for key in ("scene_path", "dataset_path"):
        value = collection.get(key, "")
        if not isinstance(value, str):
            raise ConfigError(
                "collection_config_type: collection.%s 必须是字符串" % key)
        collection[key] = value
    if collection["dataset_path"]:
        if not os.path.isabs(collection["dataset_path"]):
            raise ConfigError(
                "collection_config_dataset_path_absolute: "
                "collection.dataset_path 必须是绝对路径: %s"
                % collection["dataset_path"])
        normalized = os.path.normpath(collection["dataset_path"])
        if normalized == os.path.dirname(normalized):
            raise ConfigError(
                "collection_config_dataset_path: "
                "collection.dataset_path 不能是根目录")
        collection["dataset_path"] = normalized
    batch = collection.get("batch", False)
    if not isinstance(batch, bool):
        raise ConfigError(
            "collection_config_type: collection.batch 必须是布尔值")
    collection["batch"] = batch
    for key, default in (
            ("rviz", False), ("assume_yes", False), ("attach", True),
            ("clean_tmp", False),
            ("stop_on_error", False), ("dry_run", False)):
        value = collection.get(key, default)
        if not isinstance(value, bool):
            raise ConfigError(
                "collection_config_type: collection.%s 必须是布尔值" % key)
        collection[key] = value
    start_at = collection.get("start_at", "")
    if not isinstance(start_at, str):
        raise ConfigError(
            "collection_config_type: collection.start_at 必须是字符串")
    collection["start_at"] = start_at
    task = _section(config, "task")
    _check_keys(task, "task", "task")
    _integer(task, "groups", "task.groups", 1)
    if "targets" not in task:
        raise ConfigError(
            "collection_config_targets_required: %s 任务需要 task.targets"
            % target_type)
    _integer(task, "targets", "task.targets", 1)

    caption = config.get("caption")
    if caption is None:
        caption = {}
    elif not isinstance(caption, dict):
        raise ConfigError("collection_config_type: caption 必须是映射")
    _check_keys(caption, "caption", "caption")
    if "vlm_config" in caption:
        vlm_config = caption.get("vlm_config")
        if not isinstance(vlm_config, str):
            raise ConfigError(
                "collection_config_type: caption.vlm_config 必须是字符串")
        if not vlm_config.strip():
            raise ConfigError(
                "caption_vlm_config_required: caption.vlm_config 不能为空；"
                "请运行 scripts/setup_caption.sh")
    else:
        vlm_config = DEFAULT_CAPTION_VLM_CONFIG
    caption["vlm_config"] = vlm_config
    force = caption.get("force", False)
    if not isinstance(force, bool):
        raise ConfigError(
            "collection_config_type: caption.force 必须是布尔值")
    caption["force"] = force
    if not collection["record_color"]:
        raise ConfigError(
            "caption_requires_record_color: 自动 caption 始终启用，"
            "collection.record_color 必须为 true")
    config["caption"] = caption

    _validate_batch(config)
    _collect_scope(config)


def _validate_batch(config):
    batch = config.get("batch")
    if batch is None:
        batch = {}
    elif not isinstance(batch, dict):
        raise ConfigError("collection_config_type: batch 必须是映射")
    _check_keys(batch, "batch", "batch")
    config["batch"] = batch

    batch_id = batch.get("batch_id", "")
    if not isinstance(batch_id, str):
        raise ConfigError("collection_config_type: batch.batch_id 必须是字符串")
    if batch_id and not re.fullmatch(r"[A-Za-z0-9._-]+", batch_id):
        raise ConfigError(
            "collection_config_batch_id_invalid: batch.batch_id "
            "只能包含字母、数字、点、下划线、横线: %s" % batch_id)
    batch["batch_id"] = batch_id

    concurrency = batch.get("concurrency", "auto")
    if isinstance(concurrency, bool):
        raise ConfigError(
            "collection_config_type: batch.concurrency 必须是 auto 或正整数")
    if isinstance(concurrency, int):
        if concurrency < 1:
            raise ConfigError(
                "collection_config_range: batch.concurrency 必须 >= 1")
        concurrency = str(concurrency)
    elif isinstance(concurrency, str):
        if concurrency != "auto" and not (
                concurrency.isdigit() and int(concurrency) >= 1):
            raise ConfigError(
                "collection_config_range: batch.concurrency 必须是 auto "
                "或正整数: %s" % concurrency)
    else:
        raise ConfigError(
            "collection_config_type: batch.concurrency 必须是 auto 或正整数")
    batch["concurrency"] = concurrency

    gpu = batch.get("gpu", "")
    if not isinstance(gpu, str):
        raise ConfigError("collection_config_type: batch.gpu 必须是字符串")
    batch["gpu"] = gpu

    batch.setdefault("timeout", 3600)
    _integer(batch, "timeout", "batch.timeout", 1)

    batch.setdefault("close_partial", False)
    _boolean(batch, "close_partial", "batch.close_partial")


def validate_v_cmd(collection):
    value = collection.get("v_cmd_mps", 3.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            "collection_config_type: collection.v_cmd_mps 必须是数值")
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ConfigError(
            "collection_config_range: collection.v_cmd_mps 必须大于 0")
    collection["v_cmd_mps"] = value


def _collect_scope(config):
    """Return (datasets_dir, dataset_name, scene_name) for this run."""
    collection = config["collection"]
    dataset_path = collection.get("dataset_path", "")
    if dataset_path:
        datasets_dir = os.path.dirname(dataset_path)
        dataset_name = os.path.basename(dataset_path)
    else:
        datasets_dir = config["paths"]["datasets_dir"]
        dataset_name = config["dataset"]["name"]

    scene_path = collection.get("scene_path", "")
    if scene_path:
        if os.path.isabs(scene_path):
            scene_dir = os.path.normpath(scene_path)
            dataset_dir = os.path.normpath(
                dataset_path or os.path.join(datasets_dir, dataset_name))
            if scene_dir == dataset_dir or not scene_dir.startswith(
                    dataset_dir + os.sep):
                raise ConfigError(
                    "collection_config_scene_outside: collection.scene_path "
                    "必须位于 dataset_path 下: %s" % scene_path)
            scene_name = os.path.basename(scene_dir)
        else:
            if os.sep in scene_path or scene_path in (".", ".."):
                raise ConfigError(
                    "collection_config_scene_path: collection.scene_path "
                    "必须是场景目录名或绝对路径: %s" % scene_path)
            scene_name = scene_path
    else:
        scene_name = config["dataset"].get("target_scene", "")

    return datasets_dir, dataset_name, scene_name


def resolve_paths(config, base_dir):
    """Resolve relative data_output_dir and gsplat_params against config dir."""
    resolved = copy.deepcopy(config)
    output = resolved["paths"].get("data_output_dir", "")
    if output and not os.path.isabs(output):
        resolved["paths"]["data_output_dir"] = os.path.normpath(
            os.path.join(base_dir, output))
    params = resolved["collection"].get("gsplat_params", "")
    if params and not os.path.isabs(params):
        resolved["collection"]["gsplat_params"] = os.path.normpath(
            os.path.join(base_dir, params))
    caption = resolved.get("caption") or {}
    vlm_config = caption.get("vlm_config", "")
    if vlm_config and not os.path.isabs(vlm_config):
        caption["vlm_config"] = os.path.normpath(
            os.path.join(base_dir, vlm_config))
    return resolved


def load_collection_config(path, within=None):
    """Load, validate, and path-resolve a collection config."""
    merged, sources, _identity = load_config_chain(path)
    if within:
        root = os.path.realpath(within)
        for source in sources:
            real = os.path.realpath(source)
            if real != root and not real.startswith(root + os.sep):
                raise ConfigError(
                    "collection_config_path_outside: %s 不在 %s 下"
                    % (real, root))
    validate_config(merged)
    resolved = resolve_paths(merged, os.path.dirname(os.path.abspath(path)))
    return resolved, sources


def config_variables(config):
    """Return the unprefixed effective variable mapping for collection scripts."""
    container = config["container"]
    paths = config["paths"]
    dataset = config["dataset"]
    denoise = config["preprocess"]["denoise"]
    collection = config["collection"]
    batch = config["batch"]
    task = config["task"]
    caption = config.get("caption") or {}
    datasets_dir, dataset_name, scene_name = _collect_scope(config)

    variables = {
        "CONTAINER_NAME": container["name"],
        "CONTAINER_IMAGE": container["image"],
        "CONTAINER_RENDERER_IMAGE": container["renderer_image"],
        "VISUALIZATION_MODE": container["visualization_mode"],
        "DATASETS_DIR": datasets_dir,
        "DATA_OUTPUT_DIR": paths.get("data_output_dir", ""),
        "DATASET_NAME": dataset_name,
        "TARGET_SCENE_NAME": scene_name,
        "TARGET_TYPE": dataset["target_type"],
        "DENOISE_MAX_SIZE": denoise["max_size"],
        "DENOISE_MIN_OPACITY": denoise["min_opacity"],
        "DENOISE_SOR_NEIGHBORS": denoise["sor_neighbors"],
        "DENOISE_SOR_STD_RATIO": denoise["sor_std_ratio"],
        "MAX_SCENES_NUM": collection["max_scenes"],
        "MAX_VEL": collection["max_vel"],
        "LIDAR_RENDER_ENABLED":
            "True" if collection["lidar_render_enabled"] else "False",
        "RECORD_COLOR":
            "True" if collection["record_color"] else "False",
        "RECORD_DEPTH":
            "True" if collection["record_depth"] else "False",
        "CAPTURE_FPS": collection["capture_fps"],
        "DEPTH_WIDTH": collection["depth_width"],
        "DEPTH_HEIGHT": collection["depth_height"],
        "GSPLAT_PARAMS": collection["gsplat_params"],
        "V_CMD_MPS": collection["v_cmd_mps"],
        "COLLECT_MODE": collection["mode"],
        "COLLECT_BATCH": "True" if collection["batch"] else "False",
        "COLLECT_RVIZ": 1 if collection["rviz"] else 0,
        "COLLECT_ASSUME_YES": 1 if collection["assume_yes"] else 0,
        "COLLECT_ATTACH": 1 if collection["attach"] else 0,
        "COLLECT_CLEAN_TMP":
            "True" if collection["clean_tmp"] else "False",
        "COLLECT_START_AT": collection["start_at"],
        "COLLECT_STOP_ON_ERROR":
            "True" if collection["stop_on_error"] else "False",
        "COLLECT_DRY_RUN":
            "True" if collection["dry_run"] else "False",
        "TASK_GROUPS_NUM": task["groups"],
    }
    if "targets" in task:
        variables["TARGETS_NUM"] = task["targets"]
    variables.update({
        "BATCH_ID": batch["batch_id"],
        "BATCH_CONCURRENCY": batch["concurrency"],
        "BATCH_GPU": batch["gpu"],
        "BATCH_TIMEOUT": batch["timeout"],
        "BATCH_CLOSE_PARTIAL":
            "True" if batch["close_partial"] else "False",
        "CAPTION_VLM_CONFIG": caption.get("vlm_config", ""),
        "CAPTION_FORCE":
            "True" if caption.get("force", False) else "False",
    })
    return {name: str(value) for name, value in variables.items()}


def emit_shell(config):
    """Return shell-safe export lines for the collection scripts."""
    return [
        "export %s=%s" % (name, shlex.quote(value))
        for name, value in config_variables(config).items()
    ]

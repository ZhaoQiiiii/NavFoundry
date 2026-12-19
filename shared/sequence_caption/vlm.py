"""OpenAI-compatible structured VLM semantic caption backend."""

import base64
import copy
import io
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from shared.sequence_reader import load_sequence

from .motion import generate_motion_caption
from .prompts import (
    SEMANTIC_RESPONSE_KEYS,
    SYSTEM_PROMPT,
    VLM_PROMPT_VERSION,
    build_user_prompt,
)
from .schema import (
    SEMANTIC_TAG_VALUES,
    is_nonempty_string,
    load_caption,
    reject_caption_json_constant,
    validate_caption,
    write_caption,
)

DEFAULT_API_KEY_ENV = "NAV_FOUNDRY_CAPTION_API_KEY"
VLM_GENERATOR_NAME = "vlm-openai-compatible"
DEFAULT_FRAME_COUNT = 6
DEFAULT_MAX_SIDE = 640


def resolve_api_key(config):
    api_key_env = config.get("api_key_env") or DEFAULT_API_KEY_ENV
    if not is_nonempty_string(api_key_env):
        raise ValueError("vlm_config_invalid: api_key_env")
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise ValueError(
            "vlm_api_key_missing: %s (run scripts/setup_caption.sh)"
            % api_key_env)
    return api_key


def validate_vlm_config(config):
    if not isinstance(config, dict):
        raise ValueError("vlm_config_invalid: config must be an object")
    if not is_nonempty_string(config.get("endpoint")):
        raise ValueError("vlm_config_invalid: endpoint is required")
    if not is_nonempty_string(config.get("model")):
        raise ValueError("vlm_config_invalid: model is required")
    frame_count = config.get("frame_count", DEFAULT_FRAME_COUNT)
    if (not isinstance(frame_count, int) or isinstance(frame_count, bool)
            or frame_count <= 0):
        raise ValueError("vlm_config_invalid: frame_count must be positive")
    max_side = config.get("max_side", DEFAULT_MAX_SIDE)
    if (not isinstance(max_side, int) or isinstance(max_side, bool)
            or max_side <= 0):
        raise ValueError("vlm_config_invalid: max_side must be positive")
    for key in ("temperature", "timeout"):
        if key in config:
            value = config[key]
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or value != value):
                raise ValueError("vlm_config_invalid: %s" % key)
    if "disable_thinking" in config \
            and not isinstance(config["disable_thinking"], bool):
        raise ValueError(
            "vlm_config_invalid: disable_thinking must be a boolean")


def load_vlm_config(path):
    """Load and validate a VLM JSON config file, resolving its API key."""
    try:
        text = Path(path).read_text(encoding="utf-8")
        config = json.loads(
            text, parse_constant=reject_caption_json_constant)
    except (OSError, ValueError) as exc:
        raise ValueError(
            "invalid_vlm_config: %s (run scripts/setup_caption.sh)"
            % exc) from exc
    validate_vlm_config(config)
    resolve_api_key(config)
    return config


def sample_frame_indices(frame_total, frame_count):
    if frame_total <= 0:
        raise ValueError("rgb_required_for_vlm_caption")
    count = min(int(frame_count), frame_total)
    indices = np.linspace(0, frame_total - 1, num=count).round().astype(int)
    return list(dict.fromkeys(int(index) for index in indices))


def encode_rgb_frame(frame, max_side):
    from PIL import Image
    image = Image.fromarray(np.asarray(frame))
    width, height = image.size
    longest = max(width, height)
    if longest > max_side:
        scale = max_side / float(longest)
        size = (
            max(1, int(round(width * scale))),
            max(1, int(round(height * scale))),
        )
        resampling = getattr(Image, "Resampling", Image)
        image = image.resize(size, resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + encoded


def build_vlm_messages(sequence_dir, caption_payload, *, frame_count=6,
                       max_side=640):
    """Build OpenAI-compatible chat messages from rgb.npy and motion caption."""
    sequence = load_sequence(sequence_dir)
    rgb_path = sequence.get("rgb_path")
    if rgb_path is None:
        raise ValueError("rgb_required_for_vlm_caption")
    if frame_count <= 0:
        raise ValueError("vlm_config_invalid: frame_count must be positive")
    if max_side <= 0:
        raise ValueError("vlm_config_invalid: max_side must be positive")
    rgb = np.load(rgb_path, mmap_mode="r", allow_pickle=False)
    indices = sample_frame_indices(int(rgb.shape[0]), frame_count)
    content = [{
        "type": "text",
        "text": build_user_prompt(caption_payload, sequence.get("meta")),
    }]
    for index in indices:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": encode_rgb_frame(rgb[index], max_side),
            },
        })
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def validate_semantic_response(parsed):
    if not isinstance(parsed, dict):
        raise ValueError("invalid_vlm_semantic: response must be an object")
    if set(parsed) != set(SEMANTIC_RESPONSE_KEYS):
        missing = sorted(set(SEMANTIC_RESPONSE_KEYS) - set(parsed))
        extra = sorted(set(parsed) - set(SEMANTIC_RESPONSE_KEYS))
        raise ValueError(
            "invalid_vlm_semantic: keys mismatch missing=%s extra=%s"
            % (missing, extra))
    for key in ("camera_motion", "scene_summary", "shot_summary"):
        if not is_nonempty_string(parsed.get(key)):
            raise ValueError(
                "invalid_vlm_semantic: %s must be a non-empty string" % key)
    for key in ("motion_trends", "scene_keywords"):
        value = parsed.get(key)
        if not isinstance(value, list) \
                or any(not is_nonempty_string(item) for item in value):
            raise ValueError(
                "invalid_vlm_semantic: %s must be a list of non-empty strings"
                % key)
    tags = parsed.get("tags")
    if not isinstance(tags, dict) or set(tags) != set(SEMANTIC_TAG_VALUES):
        raise ValueError(
            "invalid_vlm_semantic: tags must contain exactly %s"
            % ", ".join(SEMANTIC_TAG_VALUES))
    for key, allowed in SEMANTIC_TAG_VALUES.items():
        if tags.get(key) not in allowed:
            raise ValueError(
                "invalid_vlm_semantic: tags.%s must be one of %s"
                % (key, ", ".join(allowed)))
    return parsed


def strip_markdown_fence(text):
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 2 or lines[-1].strip() != "```":
        return stripped
    return "\n".join(lines[1:-1]).strip()


def parse_vlm_response(text):
    """Parse and strictly validate a VLM JSON response."""
    if not isinstance(text, str):
        raise ValueError("invalid_vlm_json: response content must be a string")
    try:
        parsed = json.loads(
            strip_markdown_fence(text),
            parse_constant=reject_caption_json_constant)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_vlm_json: %s" % exc) from exc
    return validate_semantic_response(parsed)


def build_vlm_request_payload(messages, config):
    payload = {
        "model": config["model"],
        "messages": messages,
        "temperature": float(config.get("temperature", 0.0)),
    }
    if config.get("disable_thinking") is True:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def request_vlm(messages, config):
    """Send one OpenAI-compatible chat-completions request and return text."""
    validate_vlm_config(config)
    api_key = resolve_api_key(config)
    endpoint = config["endpoint"].strip()
    if endpoint.rstrip("/").endswith("/v1"):
        endpoint = endpoint.rstrip("/") + "/chat/completions"
    payload = build_vlm_request_payload(messages, config)
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
        },
        method="POST",
    )
    timeout = float(config.get("timeout", 120))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:500]
        except OSError:
            detail = ""
        raise ValueError(
            "vlm_request_failed: HTTP %s %s" % (exc.code, detail)) from exc
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise ValueError("vlm_request_failed: %s" % exc) from exc
    try:
        response_payload = json.loads(body.decode("utf-8"))
        content = response_payload["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ValueError("invalid_vlm_response: %s" % exc) from exc
    if not isinstance(content, str):
        raise ValueError("invalid_vlm_response: content must be a string")
    return content


def load_valid_existing_caption(sequence_dir):
    try:
        loaded = load_caption(sequence_dir)
    except ValueError:
        return None
    if loaded is None:
        return None
    if validate_caption(loaded, sequence_dir=sequence_dir)["passed"]:
        return loaded
    return None


def annotate_with_vlm(sequence_dir, *, config, transport=None, existing=None):
    """Add structured VLM semantic captions to a sequence's caption.json."""
    sequence_dir = Path(sequence_dir)
    validate_vlm_config(config)
    resolve_api_key(config)
    if existing is not None:
        payload = copy.deepcopy(existing)
    else:
        loaded = load_valid_existing_caption(sequence_dir)
        if loaded is not None:
            payload = copy.deepcopy(loaded)
        else:
            payload = generate_motion_caption(sequence_dir)
    frame_count = int(config.get("frame_count", DEFAULT_FRAME_COUNT))
    max_side = int(config.get("max_side", DEFAULT_MAX_SIDE))
    messages = build_vlm_messages(
        sequence_dir, payload, frame_count=frame_count, max_side=max_side)
    if transport is not None:
        response_text = transport(messages, config)
    else:
        response_text = request_vlm(messages, config)
    semantic = parse_vlm_response(response_text)
    sent_frames = sum(
        1 for item in messages[1]["content"]
        if isinstance(item, dict) and item.get("type") == "image_url")
    payload["caption_type"] = "trajectory_motion_with_semantic"
    payload["semantic"] = dict(semantic)
    payload["semantic"]["generator"] = {
        "name": VLM_GENERATOR_NAME,
        "model": config["model"],
        "prompt_version": VLM_PROMPT_VERSION,
        "frame_count": sent_frames,
    }
    payload["generated_at"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds")
    report = validate_caption(payload, sequence_dir=sequence_dir)
    if not report["passed"]:
        raise ValueError(
            "invalid_caption_payload: " + "; ".join(report["errors"]))
    write_caption(sequence_dir, payload)
    return payload

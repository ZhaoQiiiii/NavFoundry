"""Resolve a captioning VLM endpoint (url, model, api_keys) from the registries.

The captioning tasks pass a small ``vlm`` config dict (type + model, optionally
overriding ``api_keys``); this module turns that into a concrete endpoint by
looking it up in :mod:`api_config` (cloud) or :mod:`local_config` (self-hosted).

API keys live in the config files (or are passed via ``api_keys`` override),
never environment variables. When several keys are present the VLM client
round-robins across them for load balancing.
"""

from typing import Any, Dict, List, Optional

from wm_pipeline.tasks.annotation.caption.server.api_config import api_config
from wm_pipeline.tasks.annotation.caption.server.local_config import local_config


def resolve_endpoint(
    vlm_type: str,
    model: str,
    api_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Resolve an endpoint definition for ``(vlm_type, model)``.

    Args:
        vlm_type: ``"api"`` (cloud) or ``"local"`` (self-hosted).
        model: Logical model name registered in the matching config.
        api_keys: Optional explicit key list that overrides the registry's
            ``api_keys``. Useful for passing credentials through ``wm_config``
            without editing the registry.

    Returns:
        ``{"url": str, "model": str, "api_keys": List[str]}``.

    Raises:
        ValueError: Unknown ``vlm_type``, unregistered ``model``, or an ``api``
            endpoint resolved with no keys.
    """
    if vlm_type == "api":
        entry = api_config.get(model)
    elif vlm_type == "local":
        entry = local_config.get(model)
    else:
        raise ValueError(f"Invalid VLM type: {vlm_type!r} (expected 'api' or 'local')")

    if entry is None:
        raise ValueError(f"Model {model!r} not registered in {vlm_type} config")

    keys = list(api_keys) if api_keys else list(entry.get("api_keys", []))
    keys = [k.strip() for k in keys if isinstance(k, str) and k.strip()]

    if vlm_type == "api" and not keys:
        raise ValueError(
            f"No api_keys configured for api model {model!r}. "
            "Add keys to api_config.py or pass vlm.api_keys in the task config."
        )

    return {
        "url": entry["url"],
        "model": entry["model"],
        "api_keys": keys,
    }

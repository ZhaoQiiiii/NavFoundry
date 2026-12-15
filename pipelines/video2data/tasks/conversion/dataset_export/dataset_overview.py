"""Dataset-level overview rendering for sequence package root pages.

The root overview is a frozen export snapshot built from the sequence index;
it never reads the root manifest it is packaged into. Review pages inject the
verified video id as an API prefix and reference shared package assets.
"""

import json
import re
from pathlib import Path

OVERVIEW_SCHEMA = "zero-foundry/sequence-dataset-overview-v1"
OVERVIEW_PLACEHOLDER = "__OVERVIEW__"
API_PREFIX_PLACEHOLDER = "__API_PREFIX__"


def _source_name(source):
    origin_name = source.get("origin_name")
    if isinstance(origin_name, str) and origin_name.strip():
        return origin_name
    aliases = source.get("aliases") or []
    if aliases:
        return Path(str(aliases[0])).name
    return "video_" + str(source.get("video_id", ""))[:12]


def build_video_overview(index, generated_at):
    """Return the frozen root overview built only from the sequence index."""
    sources = []
    for source in index.get("sources") or []:
        counts = source.get("counts") or {}
        video_id = source["video_id"]
        sources.append({
            "video_id": video_id,
            "name": _source_name(source),
            "aliases": list(source.get("aliases") or []),
            "status": source.get("status") or "unknown",
            "sequences": int(counts.get("sequences", 0) or 0),
            "frames": int(counts.get("frames", 0) or 0),
            "reasons": list(source.get("reasons") or []),
            "review_path": (source.get("review_path")
                            or "video_%s/review/index.html" % video_id),
        })
    return {
        "schema": OVERVIEW_SCHEMA,
        "dataset_id": index.get("dataset_id"),
        "generated_at": generated_at,
        "frozen": True,
        "counts": dict(index.get("counts") or {}),
        "sources": sources,
    }


def overview_json(overview):
    """Serialize the overview safely for an HTML script block."""
    text = json.dumps(overview, ensure_ascii=False, separators=(",", ":"))
    return (text.replace("<", "\\u003c")
                .replace(">", "\\u003e")
                .replace("&", "\\u0026"))


def render_video_overview(overview, template_text):
    return template_text.replace(OVERVIEW_PLACEHOLDER,
                                 overview_json(overview))


def render_video_review(video_id, template_text):
    if not isinstance(video_id, str) or not re.fullmatch(
            r"[0-9a-f]{64}", video_id):
        raise ValueError("invalid_video_id")
    return template_text.replace(API_PREFIX_PLACEHOLDER,
                                 "/api/videos/video_" + video_id)

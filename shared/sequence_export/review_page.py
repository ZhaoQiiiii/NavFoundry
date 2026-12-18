"""Shared single-file review page rendering helpers.

Both pipelines render the same HTML template with producer-specific text and
embedded review data.  The template itself imports no pipeline modules and the
renderer depends only on the Python standard library.
"""

import html
import json
from pathlib import Path

REVIEW_PAGE_SCHEMA = "zero-foundry/sequence-review-page"
REVIEW_DECISIONS_SCHEMA = "zero-foundry/sequence-review-decisions"
REVIEW_PAGE_FILENAME = "review.html"
REVIEW_TEMPLATE_PATH = Path(__file__).with_name("review_page_template.html")

TEXT_TOKENS = {
    "__SEARCH_PLACEHOLDER__": "search_placeholder",
    "__SOURCE_TITLE_DEFAULT__": "source_default_title",
    "__SOURCE_EMPTY__": "source_empty",
    "__GENERATED_PANEL_TITLE__": "generated_panel_title",
    "__RGB_PLACEHOLDER__": "rgb_placeholder",
    "__DEPTH_PLACEHOLDER__": "depth_placeholder",
    "__TRAJECTORY_PLACEHOLDER__": "trajectory_placeholder",
    "__ORIGINAL_PANEL_TITLE__": "original_panel_title",
    "__ORIGINAL_PLACEHOLDER__": "original_placeholder",
    "__REVIEW_PANEL_TITLE__": "review_panel_title",
    "__DECISION_KEEP_SUB__": "decision_keep_sub",
    "__DECISION_PENDING_SUB__": "decision_pending_sub",
    "__DECISION_REJECT_SUB__": "decision_reject_sub",
}


def json_for_script(value):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False)
    return (text.replace("<", "\\u003c")
                .replace(">", "\\u003e")
                .replace("&", "\\u0026"))


def render_review_page(template_text, review_data, *, title, text=None,
                       pipeline_script=""):
    text = dict(text or {})
    replacements = {
        "__TITLE__": html.escape(title),
        "__PAGE_TEXT__": json_for_script(text),
        "__REVIEW_DATA__": json_for_script(review_data),
        "__PIPELINE_SCRIPT__": pipeline_script or "",
    }
    for token, key in TEXT_TOKENS.items():
        replacements[token] = html.escape(str(text.get(key, "")))
    rendered = template_text
    for token, value in replacements.items():
        rendered = rendered.replace(token, value)
    return rendered

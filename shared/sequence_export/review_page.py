"""Shared single-file review page rendering helpers.

Both pipelines render the same HTML template with producer-specific text and
embedded review data.  The template itself imports no pipeline modules and the
renderer depends only on the Python standard library.
"""

import html
import json
from pathlib import Path

REVIEW_PAGE_SCHEMA = "nav-foundry/sequence-review-page"
REVIEW_DECISIONS_SCHEMA = "nav-foundry/sequence-review-decisions"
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
    "__CAPTION_PLACEHOLDER__": "caption_placeholder",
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


REVIEW_BRIDGE_SCRIPT = r'''<script>
(() => {
  const dataNode = document.getElementById("review-data");
  if (!dataNode) return;
  let datasetId = "";
  try { datasetId = JSON.parse(dataNode.textContent).dataset_id || ""; }
  catch (error) { return; }
  const decisionsKey = "nav-foundry/review:" + datasetId;
  const processedKey = "nav-foundry/review-processed:" + datasetId;
  const submitted = new Set();

  function readStored(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      if (!raw) return fallback;
      const value = JSON.parse(raw);
      return value && typeof value === "object" ? value : fallback;
    } catch (error) { return fallback; }
  }

  function snapshot() {
    try {
      if (typeof state === "object" && state) {
        return {
          decisions: state.decisions || {},
          processed: Array.isArray(state.processed) ? state.processed : [],
        };
      }
    } catch (error) {}
    const decisions = readStored(decisionsKey, {});
    const processed = readStored(processedKey, []);
    return {
      decisions: decisions && !Array.isArray(decisions) ? decisions : {},
      processed: Array.isArray(processed) ? processed : [],
    };
  }

  async function submit(videoId, decisions) {
    if (submitted.has(videoId)) return;
    const response = await fetch("/api/process", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        dataset_id: datasetId,
        video_id: videoId,
        decisions,
      }),
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(detail || ("HTTP " + response.status));
    }
    submitted.add(videoId);
  }

  document.addEventListener("click", (event) => {
    const button = event.target && event.target.closest
      ? event.target.closest("#batch-process") : null;
    if (!button || button.disabled) return;
    const before = new Set(snapshot().processed);
    setTimeout(async () => {
      const current = snapshot();
      const decisions = Object.values(current.decisions || {});
      for (const videoId of current.processed) {
        if (before.has(videoId)) continue;
        try { await submit(videoId, decisions); }
        catch (error) { window.alert("保存复核结果失败：" + error.message); }
      }
    }, 0);
  }, true);
})();
</script>'''


def inject_review_bridge(html_text):
    marker = "</body>"
    position = html_text.lower().rfind(marker)
    if position < 0:
        return html_text + "\n" + REVIEW_BRIDGE_SCRIPT + "\n"
    return (html_text[:position] + REVIEW_BRIDGE_SCRIPT + "\n"
            + html_text[position:])

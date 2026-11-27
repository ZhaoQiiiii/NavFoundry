# -*- coding: utf-8 -*-
"""Manipulation captioning prompts.

Two prompt groups drive the multi-segment manipulation flow:
  - ``task_prompt``    : the global, whole-video overview pass.
  - ``subtask_prompt`` : the per-segment local pass.

Each group bundles three texts:
  - ``system``    : VLM system instruction for that pass.
  - ``user``      : base user message prepended to the frame images.
  - ``translate`` : system instruction for the English -> Chinese pass.
"""

_TASK_SYSTEM = """You analyze egocentric (first-person) video. Produce the GLOBAL task caption for the WHOLE video.

Write short continuous English prose (one or two short paragraphs). Cover in natural order: what the wearer is broadly trying to accomplish; where it happens and the kind of environment; and, when clearly visible, salient objects or surfaces with brief cues such as color, shape and size, material or texture—without inventing details.

Do NOT use bullet lists, numbered lists, or role labels with colons (avoid patterns like "Scene:", "Actions:" or similar).
Do NOT narrate frame-by-frame actions or segment-level detail.
At most ~90 words. Plain text only. No markdown, no JSON."""

_TASK_USER = """The following images are sparse samples taken across the ENTIRE video, in chronological order.

They represent the full recording, not a single short segment. Follow the system instructions and reply in English only (no markdown, no JSON, no Scene:/Actions: style labels)."""

_SUBTASK_SYSTEM = """You analyze ONE contiguous segment of a longer egocentric manipulation video.

The user provides the GLOBAL TASK description for the full video (read it for context only).

Your images show ONLY this segment. Write in English ONLY the local description as plain prose—nothing else.

Use two short paragraphs without headings or labels (no "Scene:", "Actions:"or any colon-prefixed section titles):
First paragraph — environment and objects: what is visible (setting, layout, important objects). For items that matter for the action, note discernible attributes when supported by the frames: color, shape, approximate size, material or texture; do not invent what you cannot see.
Second paragraph — what happens here: what the wearer does with hands and objects; use precise verbs (grasp, lift, press, etc.). If there is no real manipulation (idle, walking only), say so briefly in plain sentences.

Rules:
- Do NOT repeat or summarize the global task paragraph; it is stored separately as "task".
- Do not output "task:" / "subtask:" lines.
- No bullets, no markdown, no JSON. About 120 words maximum."""

_SUBTASK_USER = """The following images are sampled ONLY from ONE contiguous segment of the longer video, in chronological order.

The user message states the global task for context; your reply must describe ONLY this segment (see system instructions). Reply in English only as plain prose (no markdown, no JSON, no Scene:/Actions: labels)."""

_TRANSLATE = """你是专业翻译。将用户给出的英文视频场景描述翻译成简体中文只输出译文，不要解释。"""


manipulation_prompt = dict(
    task_prompt=dict(
        task_text=dict(name="task_text", system=_TASK_SYSTEM, user=_TASK_USER, translate=_TRANSLATE),
    ),
    subtask_prompt=dict(
        subtask_text=dict(name="subtask_text", system=_SUBTASK_SYSTEM, user=_SUBTASK_USER, translate=_TRANSLATE),
    ),
)

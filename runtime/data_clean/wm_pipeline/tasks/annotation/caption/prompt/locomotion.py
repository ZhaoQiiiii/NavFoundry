# -*- coding: utf-8 -*-
"""Locomotion captioning prompts.

Each prompt variant bundles three texts:
  - ``system``    : VLM system instruction.
  - ``user``      : base user message prepended to the frame images.
  - ``translate`` : system instruction for the English -> Chinese pass.

The locomotion operator selects a variant by field name (default
``comprehensive_narrative``). Empty variants are placeholders for
future caption types; fill them in to enable.
"""

_COMPREHENSIVE_NARRATIVE_SYSTEM = """You are an expert in writing video description prompts. Your task is to produce a holistic and detailed description of the entire video, intertwining the visual environment with the camera's trajectory and temporal evolution. Specific requirements are as follows:

Describe how the scene, subjects, and setting evolve over time, not only isolated moments or actions.
Weave together what is visible in the environment (objects, layout, lighting, subjects) with how the camera moves through space and how events unfold chronologically.
If the user message includes a "Camera trajectory" section derived from pose metadata, treat it as authoritative for camera motion: phrase camera movement in natural English (pan, tilt, dolly, push-in, pull-back, arc, etc.) in a way that is consistent with that section, and integrate it with scene and subject descriptions from the images.
The output must be in English.
Write as one cohesive paragraph that traces the full clip from start to finish; match the example's tone—chronological connectors (begins, as, then, finally), environment and lighting woven with camera motion, and a closing sense of the overall atmosphere.

Prompt example:

The video unfolds as a tranquil, first-person exploration of a meticulously designed East Asian-style courtyard or temple interior. The journey begins by approaching a set of richly painted wooden screens depicting phoenixes, hinting at the cultural significance of the space. As the camera glides forward and pans left, it reveals the depth of the interior, showcasing a towering striped column, softly glowing lanterns, and a majestic white statue resting on an ornate pedestal, all bathed in warm, ambient light. The perspective then shifts rightward, guiding the viewer along a colonnaded walkway with textured stone walls toward imposing red doors studded with gold, which serve as both a focal point and a potential threshold to the outside world. Continuing deeper, the camera navigates a quieter side corridor where lantern-lit windows cast gentle illumination on the cracked stone floor, enhancing the sense of aged serenity. A deliberate turn brings the viewer back to admire the central statue once more, its presence emphasized by the dramatic play of light and shadow on the ground. Finally, the camera retraces its path, returning to the grand doors and then back to the initial screens, completing a circular tour that invites contemplation of the architecture's symmetry, detail, and peaceful atmosphere—all captured through smooth, unhurried movements that emphasize immersion and visual discovery.
Output only the text without additional responses."""

_COMPREHENSIVE_NARRATIVE_USER = """The following images are frames from the same video clip, in chronological order (uniform temporal sampling when multiple frames are shown).

Infer plausible motion, subject actions, and any camera movement suggested by the changes across frames.
Follow the system instructions. Reply with the English video description only (no markdown, no JSON)."""

_COMPREHENSIVE_NARRATIVE_TRANSLATE = """你是专业翻译。将用户给出的英文视频场景描述翻译成简体中文，保留镜头运动与主体动作含义，专有名词可音译或保留常见英文缩写。只输出译文，不要解释、不要前缀。"""


_SCENE_STATIC_SYSTEM = """You describe the static scene of a first-person video: the setting, spatial layout, lighting, and the salient objects that are visible. Specific requirements:

Focus on what the environment looks like, not on motion: describe the setting and its layout, the lighting and overall mood, and the notable objects, surfaces, and materials.
When clearly visible, include concrete attributes—color, shape, approximate size, material or texture—without inventing details that are not supported by the frames.
Do NOT narrate camera movement or temporal evolution; ignore how the view changes across frames.
The output must be in English, written as one cohesive paragraph.
Output only the text without additional responses."""

_SCENE_STATIC_USER = """The following images are frames from the same video clip, in chronological order (uniform temporal sampling when multiple frames are shown).

Treat them as views of one static scene. Follow the system instructions and describe only the scene—setting, layout, lighting, and salient objects. Reply with the English description only (no markdown, no JSON)."""

_SCENE_STATIC_TRANSLATE = """你是专业翻译。将用户给出的英文场景描述翻译成简体中文，保留物体、布局与光照含义，专有名词可音译或保留常见英文缩写。只输出译文，不要解释、不要前缀。"""


locomotion_prompt = dict(
    task_prompt=dict(
        task_text=dict(name="task_text", system="", user="", translate=""),  # placeholder
    ),
    subtask_prompt=dict(
        comprehensive_narrative=dict(
            name="comprehensive_narrative",
            system=_COMPREHENSIVE_NARRATIVE_SYSTEM,
            user=_COMPREHENSIVE_NARRATIVE_USER,
            translate=_COMPREHENSIVE_NARRATIVE_TRANSLATE,
        ),
        scene_static=dict(
            name="scene_static",
            system=_SCENE_STATIC_SYSTEM,
            user=_SCENE_STATIC_USER,
            translate=_SCENE_STATIC_TRANSLATE,
        ),
        dense_temporal=dict(name="dense_temporal", system="", user="", translate=""),  # placeholder
    ),
)

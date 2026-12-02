"""Shared scaffolding for the captioning operators (segment-level, unified).

:class:`BaseCaptionTask` holds the entire task/subtask double-pass flow shared by
the locomotion and manipulation operators. It consumes the upstream segmentation
output (top-level ``segments`` + pre-extracted frames under
``output_dir/frames/<stem>/<segment_id>/``) and writes the 2.0
``caption_<type>`` delivery block plus the ``annotation_info.caption`` bookkeeping.

Config keys (passed under ``tasks.<name>`` in the workflow config):

- ``runtime`` (required): ``dict(num_workers, device, workers_per_gpu, overwrite)``
  — see :class:`core.base_task.BaseTask`.
- ``vlm`` (required): endpoint + call params; ``type`` and ``model`` are required,
  the rest optional (see :meth:`VLMClient.from_config`).
- ``translate`` (optional, default True): run the English->Chinese pass.
- ``prompt_fields`` (required): ``dict(task=[...], subtask=[...])``. Each element is
  a field name (``str``) — or a ``dict`` with required ``name`` and optional
  ``variant`` (prompt key, default = name) / ``max_tokens``. Names index
  ``prompt/<type>.py``'s ``task_prompt`` / ``subtask_prompt`` by the entry's
  ``name``. ``subtask`` must be non-empty; ``task`` may be empty. Selecting an
  empty-bodied variant raises at build time.
- ``task_max_frames`` (optional, default 5): frames sampled for the
  whole-video task pass.
- ``task_max_tokens`` (optional, default 384): task-pass output budget.
- ``subtask_max_frames`` (optional, default 5): frames sampled per segment for
  the subtask pass.
- ``subtask_max_tokens`` (optional, default 768): per-segment subtask budget.

The task pass runs only when ``prompt_fields.task`` is non-empty AND the video has
more than one valid segment; otherwise ``task_text`` is "".

Caption is a *segment-level* operator: when a segment fails (no frames, or the VLM
errors) its top-level ``segments[i].is_valid`` is set to ``False`` so later
segment-level operators skip it; a segment already marked invalid upstream is
emitted with empty field text and never sent to the VLM. The whole-video
``is_valid`` is never touched here.

Subclasses supply only identity methods (``_task_name`` / ``_section_key`` /
``_caption_type`` / ``_prompts``) and the optional ``_segment_extra_user`` hook
(locomotion injects a camera-trajectory hint).
"""

from pathlib import Path
from typing import Any, List, Optional, Tuple

from core.base_task import BaseTask
from common import DataSaver

from wm_pipeline.tasks.annotation.caption.client.vlm_client import (
    VLMClient, looks_mostly_chinese, strip_wrapping,
)
from wm_pipeline.tasks.annotation.caption.utils import frames as fs

SECTION = "annotation_info"


class BaseCaptionTask(BaseTask):
    """Common base: unified task/subtask double pass; subclasses differ only by
    identity methods + the optional ``_segment_extra_user`` hook (loco=camera)."""

    # Extra task-level config blocks a subclass reads beyond the shared ones.
    _EXTRA_BLOCKS: tuple = ()

    def __init__(self, input_path: Path, output_path: Path, **kwargs: Any) -> None:
        self._input_path = Path(input_path)
        self._output_path = Path(output_path)
        super().__init__(name=self._task_name(), config=kwargs)
        self.saver = DataSaver(self.output_path, info_section=SECTION)
        self._client: Optional[VLMClient] = None

    # ---- subclass hooks ----
    def _task_name(self) -> str: raise NotImplementedError
    def _section_key(self) -> str: raise NotImplementedError
    def _caption_type(self) -> str: raise NotImplementedError
    def _prompts(self) -> dict: raise NotImplementedError  # {task_prompt, subtask_prompt}

    def _segment_extra_user(self, item: dict, seg: dict, field_name: str) -> str:
        """Per-segment extra user text (loco overrides for camera). Default none."""
        return ""

    def _validate_blocks(self) -> None:
        """Subclass hook: validate _EXTRA_BLOCKS after build. Default no-op."""
        return None

    # ---- build ----
    def build_task(self) -> None:
        self.input_path = self._input_path
        self.output_path = self._output_path
        cfg = self.config
        vlm = cfg.get("vlm", {})
        if not vlm.get("type") or not vlm.get("model"):
            raise ValueError(f"{self.name} requires vlm config with 'type' and 'model'")
        self.params["vlm"] = vlm
        self.params["translate"] = bool(cfg.get("translate", True))
        self.params["task_max_frames"] = int(cfg.get("task_max_frames", 5))
        self.params["task_max_tokens"] = int(cfg.get("task_max_tokens", 384))
        self.params["subtask_max_frames"] = int(cfg.get("subtask_max_frames", 5))
        self.params["subtask_max_tokens"] = int(cfg.get("subtask_max_tokens", 768))
        for key in self._EXTRA_BLOCKS:
            self.params[key] = cfg.get(key, {})

        pf = cfg.get("prompt_fields")
        if not isinstance(pf, dict) or "task" not in pf or "subtask" not in pf:
            raise ValueError(f"{self.name} requires prompt_fields=dict(task=[...], subtask=[...])")
        self.params["prompt_fields"] = pf  # survive worker re-init
        prompts = self._prompts()
        self._task_fields = [self._resolve_field(f, prompts["task_prompt"],
                             self.params["task_max_tokens"]) for f in pf["task"]]
        self._subtask_fields = [self._resolve_field(f, prompts["subtask_prompt"],
                                self.params["subtask_max_tokens"]) for f in pf["subtask"]]
        if not self._subtask_fields:
            raise ValueError(f"{self.name} requires at least one subtask field")
        names = [f["name"] for f in self._task_fields + self._subtask_fields]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate field names in {self.name}: {names}")
        self._validate_blocks()

    def _resolve_field(self, field, group: dict, default_max_tokens: int) -> dict:
        """Normalize one field spec (str or dict) against its prompt group."""
        if isinstance(field, str):
            field = {"name": field}
        name = (field.get("name") or "").strip()
        if not name:
            raise ValueError(f"{self.name}: field spec missing 'name': {field!r}")
        variant = field.get("variant", name)
        if variant not in group:
            raise ValueError(
                f"{self.name}: unknown prompt variant {variant!r}. Available: {sorted(group)}")
        base = group[variant]
        system = (base.get("system") or "").strip()
        user = (base.get("user") or "").strip()
        if not system or not user:
            raise ValueError(
                f"{self.name}: field {name!r} (variant {variant!r}) has empty system/user; "
                "fill prompt/*.py or pick another variant")
        return {
            "name": name,
            "system": system,
            "user": user,
            "translate_prompt": (base.get("translate") or "").strip(),
            "max_tokens": field.get("max_tokens", default_max_tokens),
        }

    # ---- shared helpers ----
    def _vlm(self) -> VLMClient:
        if self._client is None:
            self._client = VLMClient.from_config(self.params.get("vlm", {}))
        return self._client

    def _caption(self, client, system, user, frame_paths, extra_user="", max_tokens=None) -> str:
        if extra_user:
            user = f"{user.rstrip()}\n\n{extra_user}"
        return (client.call_vlm(system, user, frame_paths=frame_paths,
                                max_tokens=max_tokens, empty_error="empty VLM caption") or "").strip()

    def _translate(self, client, english_text, system_prompt) -> str:
        s = (english_text or "").strip()
        if not s:
            return ""
        if looks_mostly_chinese(s):
            return s
        return client.call_vlm(system_prompt, s, model=client.text_model,
                               temperature=client.translate_temperature,
                               max_tokens=client.translate_max_tokens,
                               parse=strip_wrapping, empty_error="empty translation from model")

    def _empty_subtask_fields(self) -> dict:
        out: dict = {}
        for f in self._subtask_fields:
            out[f["name"]] = ""
            out[f"{f['name']}_zh"] = ""
        return out

    def _seg_base(self, seg: dict) -> dict:
        return {"segment_id": seg.get("segment_id"),
                "start_idx": seg.get("start_idx"), "end_idx": seg.get("end_idx")}

    def _run_task_pass(self, client, valid_segs) -> Tuple[str, str]:
        """First task field over all valid-segment frames; ('','') when no task
        field or <=1 valid segment."""
        if not self._task_fields or len(valid_segs) <= 1:
            return "", ""
        field = self._task_fields[0]
        all_frames = [p for _seg, frames in valid_segs for p in frames]
        overview = fs.uniform_subset(all_frames, self.params["task_max_frames"])
        en = self._caption(client, field["system"], field["user"],
                           overview, max_tokens=field["max_tokens"])
        zh = (self._translate(client, en, field["translate_prompt"])
              if self.params["translate"] and en else "")
        return en, zh

    def _subtask_extra_user(self, item, seg, field_name, task_text_en) -> str:
        parts: List[str] = []
        if task_text_en.strip():
            parts.append("Global task (full video — context only, do not repeat):\n" + task_text_en)
        hook = self._segment_extra_user(item, seg, field_name)
        if hook:
            parts.append(hook)
        parts.append(f"Segment meta: inclusive frame indices {seg.get('start_idx')} through {seg.get('end_idx')}.")
        return "\n\n".join(parts)

    def process_once(self, item: dict) -> Any:
        video_path_str = item.get("video_path")
        if not video_path_str:
            self.saver.save_info(item, self.name,
                                 {"type": self._caption_type(), "segments": []},
                                 is_valid=False, invalid_reason="missing video_path")
            return None
        segments = item.get("segments")
        if not segments:
            self.saver.save_info(item, self.name,
                                 {"type": self._caption_type(), "segments": []},
                                 is_valid=False, invalid_reason="no segments")
            return None

        video_path = Path(video_path_str)
        client = self._vlm()
        section_key = self._section_key()
        overwrite = bool(self.params.get("overwrite", False))
        plan = self.plan_segments(item)

        # Load frames only for segments we will (re)caption; reuse/skip need none.
        frames_by_id: dict = {}
        for p in plan:
            if p["action"] in ("first", "rerun"):
                seg = p["segment"]
                frames_by_id[seg.get("segment_id")] = fs.segment_frames(
                    self.output_path, item, seg)

        # task_text: reuse a prior overview on partial rerun; compute on a full run
        # (first run or overwrite → recompute from all (re)captioned segments).
        reuse_task_text = bool(self.prior_task_info(item)) and not overwrite
        if reuse_task_text:
            prior_block = item.get(section_key) if isinstance(item.get(section_key), dict) else {}
            task_text_en = prior_block.get("task_text", "")
            task_text_zh = prior_block.get("task_text_zh", "")
        else:
            valid_segs = [(p["segment"], frames_by_id[p["segment"].get("segment_id")])
                          for p in plan
                          if p["action"] in ("first", "rerun")
                          and frames_by_id.get(p["segment"].get("segment_id"))]
            task_text_en, task_text_zh = self._run_task_pass(client, valid_segs)

        updated_segments: List[dict] = []
        caption_segments: List[dict] = []
        seg_records: List[dict] = []
        for p in plan:
            seg = p["segment"]
            action = p["action"]
            seg_id = seg.get("segment_id")
            new_seg = dict(seg)
            seg_base = self._seg_base(seg)

            if action == "skip":
                # Upstream judged this segment invalid: blank caption, no own
                # record (its absence marks "upstream-skipped" next run).
                caption_segments.append({**seg_base, **self._empty_subtask_fields()})
                updated_segments.append(new_seg)
                continue

            if action == "reuse":
                prior_row = self.reuse_prior_segment(item, section_key, seg_id)
                if prior_row:
                    row = {k: v for k, v in prior_row.items()
                           if k not in ("segment_id", "start_idx", "end_idx")}
                    new_seg["is_valid"] = True
                    caption_segments.append({**seg_base, **row})
                    seg_records.append({"segment_id": seg_id, "is_valid": True,
                                        "invalid_reason": ""})
                    updated_segments.append(new_seg)
                    continue
                action = "rerun"  # prior row gone → recaption

            # first / rerun: caption from frames.
            frames = frames_by_id.get(seg_id)
            if not frames:
                new_seg["is_valid"] = False
                caption_segments.append({**seg_base, **self._empty_subtask_fields()})
                seg_records.append({"segment_id": seg_id, "is_valid": False,
                                    "invalid_reason": "no frames"})
                updated_segments.append(new_seg)
                continue
            try:
                row = {}
                seg_frames = fs.uniform_subset(frames, self.params["subtask_max_frames"])
                for field in self._subtask_fields:
                    extra = self._subtask_extra_user(item, seg, field["name"], task_text_en)
                    en = self._caption(client, field["system"], field["user"], seg_frames,
                                       extra_user=extra, max_tokens=field["max_tokens"])
                    if not en:
                        raise ValueError(f"empty caption for field {field['name']!r}")
                    row[field["name"]] = en
                    row[f"{field['name']}_zh"] = (
                        self._translate(client, en, field["translate_prompt"])
                        if self.params["translate"] else "")
                new_seg["is_valid"] = True
                caption_segments.append({**seg_base, **row})
                seg_records.append({"segment_id": seg_id, "is_valid": True,
                                    "invalid_reason": ""})
            except Exception as e:  # noqa: BLE001 - degrade this segment
                self.logger.warning("Caption failed for %s segment %s: %s",
                                     video_path.stem, seg_id, e)
                new_seg["is_valid"] = False
                caption_segments.append({**seg_base, **self._empty_subtask_fields()})
                seg_records.append({"segment_id": seg_id, "is_valid": False,
                                    "invalid_reason": str(e)})
            updated_segments.append(new_seg)

        # Item-level rollup: a processed segment failing ⇒ invalid; all-skip ⇒ valid.
        any_processed_failed = any(r["is_valid"] is False for r in seg_records)
        item_valid = not any_processed_failed

        result_data = {"segments": updated_segments,
                       section_key: {"task_text": task_text_en,
                                     "task_text_zh": task_text_zh,
                                     "segments": caption_segments}}
        self.saver.save_result(item, result_data)
        self.saver.save_info(item, self.name,
                             {"type": self._caption_type(), "segments": seg_records},
                             is_valid=item_valid,
                             invalid_reason="" if item_valid else "segment(s) failed")
        return item

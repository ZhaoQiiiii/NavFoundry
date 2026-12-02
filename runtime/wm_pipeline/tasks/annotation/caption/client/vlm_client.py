"""Unified VLM client for captioning (qwen / seed / local share one code path).

The reference pipeline shipped two near-identical clients (``QwenClient`` /
``SeedClient``) differing only in URL, model id and API key. This module folds
them into a single :class:`VLMClient` whose endpoint is resolved from the server
registry (see :mod:`..server.config`). Every tunable — timeout, concurrency,
temperatures, token budgets, retry count — is passed in, nothing hardcoded.

A single public method, :meth:`VLMClient.call_vlm`, serves every model call:
pass ``frame_paths`` for a vision turn (images are encoded and appended), or
omit them for a text-only turn (e.g. translation). Callers supply the model,
temperature, token budget and reply parser for the turn they want; the
text-normalization helpers (:func:`parse_plain_text`, :func:`strip_wrapping`,
:func:`looks_mostly_chinese`) are exported for use at the call site.

Load balancing: when several API keys are configured, each HTTP request picks
the next key in round-robin order (thread-safe counter). The ``Authorization``
header is therefore set per-request rather than pinned to the session. A
``local`` endpoint with no keys sends no auth header.
"""

import re
import json
import time
import base64
import threading
import itertools
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import cv2
import requests

def looks_mostly_chinese(s: str) -> bool:
    """Heuristic: text is already Chinese (skip translation)."""
    s = (s or "").strip()
    if not s:
        return False
    cjk = sum(1 for c in s if "一" <= c <= "鿿")
    return cjk >= max(8, len(s) // 4)


def strip_wrapping(content: str) -> str:
    """Normalize a plain-text reply: trim surrounding backticks / quotes."""
    return (content or "").strip().strip("`").strip('"').strip("'")


def parse_plain_text(content: str) -> str:
    """Normalize a VLM reply to plain text.

    Strips markdown code fences and, if the reply is a JSON object, pulls
    ``prompt_rich`` or ``text``. Collapses whitespace.
    """
    s = (content or "").strip()
    if not s:
        return ""
    if s.startswith("```"):
        lines = s.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    if s.startswith("{"):
        try:
            j = json.loads(s)
            pr = j.get("prompt_rich")
            if isinstance(pr, str) and pr.strip():
                return re.sub(r"\s+", " ", pr.strip())
            tx = j.get("text")
            if isinstance(tx, str) and tx.strip():
                return re.sub(r"\s+", " ", tx.strip())
        except Exception:
            pass
    return re.sub(r"\s+", " ", s).strip()


def resize_image_max_side(img, max_side: int):
    """Downscale so the longest edge <= ``max_side`` (keep aspect)."""
    if img is None:
        return img
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def img_to_data_url(img_path: Path, max_side: int, jpeg_quality: int) -> str:
    """Read, downscale and base64-encode an image as a JPEG data URL."""
    img = cv2.imread(str(img_path))
    if img is None:
        with open(img_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"
    img = resize_image_max_side(img, max_side=max_side)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError(f"cv2.imencode failed: {img_path}")
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"

class VLMClient:
    """OpenAI-compatible chat client for vision captioning + text translation.

    All numeric behavior is injected; see the constructor. The same instance is
    safe to share across threads (each thread gets its own ``requests.Session``;
    key selection and the concurrency semaphore are shared).
    """

    def __init__(
        self,
        url: str,
        model: str,
        api_keys: Optional[List[str]] = None,
        *,
        text_model: Optional[str] = None,
        timeout: int = 120,
        concurrency: int = 2,
        max_retries: int = 4,
        temperature: float = 0.25,
        max_tokens: int = 512,
        translate_temperature: float = 0.2,
        translate_max_tokens: int = 1024,
        max_image_side: int = 720,
        jpeg_quality: int = 90,
    ) -> None:
        self.url = url
        self.model = model
        self.text_model = (text_model or model).strip() or model
        self.api_keys: List[str] = [k for k in (api_keys or []) if k]

        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.translate_temperature = translate_temperature
        self.translate_max_tokens = translate_max_tokens
        self.max_image_side = max_image_side
        self.jpeg_quality = jpeg_quality

        self._sem = threading.Semaphore(max(1, concurrency))
        self._key_cycle = itertools.cycle(self.api_keys) if self.api_keys else None
        self._key_lock = threading.Lock()
        self._local = threading.local()

    # ---- internals ----

    def _next_key(self) -> Optional[str]:
        """Round-robin the configured keys (thread-safe). None when unset."""
        if self._key_cycle is None:
            return None
        with self._key_lock:
            return next(self._key_cycle)

    def _session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            s = requests.Session()
            s.headers.update({"Content-Type": "application/json"})
            self._local.session = s
        return self._local.session

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        headers = {}
        key = self._next_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        resp = self._session().post(
            self.url, json=payload, headers=headers or None, timeout=self.timeout
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:800]}")
        return resp.json()

    def _build_user_content(
        self, user_text: str, frame_paths: List[Path]
    ) -> List[Dict[str, Any]]:
        content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
        for i, p in enumerate(frame_paths):
            content.append({"type": "text", "text": f"Frame {i + 1}/{len(frame_paths)}:"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": img_to_data_url(p, self.max_image_side, self.jpeg_quality)
                    },
                }
            )
        return content

    # ---- public API ----

    def call_vlm(
        self,
        system_prompt: str,
        user_text: str,
        *,
        frame_paths: Optional[List[Path]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        parse: Optional[Callable[[str], str]] = None,
        empty_error: str = "empty VLM reply",
    ) -> str:
        """Single chat-completion call with shared concurrency + retry handling.

        The one public entry point for every model call. ``user_text`` is the
        user turn; when ``frame_paths`` is given the images are appended as
        OpenAI content blocks (downscaled + base64-encoded with the client's
        ``max_image_side`` / ``jpeg_quality``), otherwise the turn is text-only.
        ``model`` / ``temperature`` / ``max_tokens`` default to the client's
        caption settings; pass the translate settings explicitly for text turns.
        ``parse`` post-processes the raw reply (defaults to
        :func:`parse_plain_text`); the result must be non-empty or it raises.

        Retries up to ``max_retries`` with bounded backoff. Raises on persistent
        failure or an empty parsed reply.
        """
        parse_fn = parse if parse is not None else parse_plain_text
        if frame_paths:
            user_content: Union[str, List[Dict[str, Any]]] = self._build_user_content(
                (user_text or "").rstrip(), frame_paths
            )
        else:
            user_content = (user_text or "").strip()

        payload = {
            "model": model or self.model,
            "messages": [
                {"role": "system", "content": (system_prompt or "").strip()},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
        }

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            if not self._sem.acquire(timeout=self.timeout + 5):
                time.sleep(1)
                continue
            try:
                data = self._post(payload)
                out = parse_fn(data["choices"][0]["message"]["content"])
                if not out:
                    raise ValueError(empty_error)
                return out
            except Exception as e:  # noqa: BLE001 - retried below
                last_err = e
                time.sleep(min(2 * attempt, 8))
            finally:
                self._sem.release()
        raise RuntimeError(f"VLM call failed after {self.max_retries} retries: {last_err}")

    @classmethod
    def from_config(cls, vlm_cfg: Dict[str, Any]) -> "VLMClient":
        """Build a client from a ``vlm`` config dict.

        Expected keys: ``type`` (api/local), ``model``; optional ``api_keys``,
        ``text_model``, ``timeout``, ``concurrency``, ``max_retries``,
        ``temperature``, ``max_tokens``, ``translate_temperature``,
        ``translate_max_tokens``, ``max_image_side``, ``jpeg_quality``.
        """
        from wm_pipeline.tasks.annotation.caption.server.config import resolve_endpoint

        endpoint = resolve_endpoint(
            vlm_cfg.get("type", "api"),
            vlm_cfg["model"],
            api_keys=vlm_cfg.get("api_keys"),
        )
        return cls(
            url=endpoint["url"],
            model=endpoint["model"],
            api_keys=endpoint["api_keys"],
            text_model=vlm_cfg.get("text_model"),
            timeout=vlm_cfg.get("timeout", 120),
            concurrency=vlm_cfg.get("concurrency", 2),
            max_retries=vlm_cfg.get("max_retries", 4),
            temperature=vlm_cfg.get("temperature", 0.25),
            max_tokens=vlm_cfg.get("max_tokens", 512),
            translate_temperature=vlm_cfg.get("translate_temperature", 0.2),
            translate_max_tokens=vlm_cfg.get("translate_max_tokens", 1024),
            max_image_side=vlm_cfg.get("max_image_side", 720),
            jpeg_quality=vlm_cfg.get("jpeg_quality", 90),
        )

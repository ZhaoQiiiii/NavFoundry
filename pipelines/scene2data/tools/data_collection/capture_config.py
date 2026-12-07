"""Capture flag parsing for the ROS data saver."""

from __future__ import annotations

import os
from typing import Mapping, Optional

TRUE_VALUES = {"1", "true", "yes", "on"}


def parse_flag(value, default=True):
    """Parse a shell/YAML boolean flag; missing values keep the default."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in TRUE_VALUES


def load_capture_flags(environ: Optional[Mapping[str, str]] = None):
    """Return (record_color, record_depth) from ZW_RECORD_* variables."""
    env = os.environ if environ is None else environ
    return (
        parse_flag(env.get("ZW_RECORD_COLOR"), True),
        parse_flag(env.get("ZW_RECORD_DEPTH"), True),
    )

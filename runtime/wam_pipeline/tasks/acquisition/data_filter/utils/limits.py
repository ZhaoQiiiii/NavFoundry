"""Data-range filtering for the data-filter operator (ontology-agnostic).

The filter config declares, per source hdf5 dataset, a per-column ``[min, max]``
range. At runtime each configured dataset is read from the source episode and
checked column-by-column, frame-by-frame against ``[min - expansion, max +
expansion]`` where ``expansion = tol * (max - min)`` (a global ratio from the
operator config). Any out-of-range or NaN value fails the whole episode.

Unit labels live on the value, not the column: a limit entry is a bare number
(radians / metres / gripper, used verbatim), ``deg(X)`` (X degrees -> radians),
or ``rad(X)`` (X radians, verbatim). Stored joint angles are radians, so a
``deg(180)`` limit normalises to pi before comparison. The engine never needs to
know which columns are angles.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml

_UNIT_RE = re.compile(r"^\s*(deg|rad)\s*\(\s*([^)]*?)\s*\)\s*$")


def parse_limit_value(v: Any) -> float:
    """Parse one limit entry to a float in the stored unit (radians for angles).

    - bare int/float (incl. +/-inf) -> returned as float
    - ``"deg(X)"`` -> X degrees converted to radians (X*pi/180); X must be finite
    - ``"rad(X)"`` -> X radians verbatim
    Raises ValueError on any other string / unparseable / deg|rad of non-finite.
    """
    if isinstance(v, bool):  # bool is an int subclass; reject to avoid True==1 surprises
        raise ValueError(f"limit value must be number or deg()/rad(), got bool {v!r}")
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = _UNIT_RE.match(v)
        if not m:
            raise ValueError(
                f"limit value {v!r} must be a number, 'deg(X)' or 'rad(X)'")
        kind, inner = m.group(1), m.group(2)
        try:
            x = float(inner)
        except ValueError:
            raise ValueError(f"limit value {v!r}: {inner!r} is not a number") from None
        if not math.isfinite(x):
            raise ValueError(f"limit value {v!r}: {kind}() requires a finite number")
        return x * math.pi / 180.0 if kind == "deg" else x
    raise ValueError(f"limit value {v!r} has unsupported type {type(v).__name__}")


def load_check_block(block: Dict[str, Any], width: int) -> Dict[str, Any]:
    """Validate + parse one check block; cache _min/_max/_cols onto it.

    ``width`` is the number of columns to check (len(cols), or the source
    dataset's column count when cols is omitted). ``min``/``max`` must each be a
    list of length ``width``. Optional ``cols`` (int list) and ``names`` (str
    list) must also have length ``width``. Raises ValueError on any structural
    error, an unparseable entry, or min > max on any column.
    """
    if not isinstance(block, dict):
        raise ValueError(f"check block must be a mapping, got {type(block).__name__}")
    parsed: Dict[str, np.ndarray] = {}
    for key in ("min", "max"):
        if key not in block:
            raise ValueError(f"check block missing required key {key!r}")
        seq = block[key]
        if not isinstance(seq, (list, tuple)):
            raise ValueError(f"check.{key} must be a list, got {type(seq).__name__}")
        if len(seq) != width:
            raise ValueError(
                f"check.{key} length {len(seq)} != check width {width}")
        parsed[key] = np.array([parse_limit_value(x) for x in seq], dtype=np.float64)
    if np.any(parsed["min"] > parsed["max"]):
        bad = int(np.argmax(parsed["min"] > parsed["max"]))
        raise ValueError(
            f"check.min[{bad}]={parsed['min'][bad]} > max[{bad}]={parsed['max'][bad]}")
    cols = block.get("cols")
    if cols is not None:
        if not isinstance(cols, (list, tuple)) or not all(
                isinstance(c, int) and not isinstance(c, bool) for c in cols):
            raise ValueError("check.cols must be a list of integers")
        if len(cols) != width:
            raise ValueError(
                f"check.cols length {len(cols)} != check width {width}")
        cols = [int(c) for c in cols]
    else:
        cols = list(range(width))
    names = block.get("names")
    if names is not None and len(names) != width:
        raise ValueError(
            f"check.names length {len(names)} != check width {width}")
    block["_min"] = parsed["min"]
    block["_max"] = parsed["max"]
    block["_cols"] = cols
    return block


def check_source_dataset(arr: np.ndarray, block: Dict[str, Any],
                         tol: float) -> Tuple[int, Any]:
    """Vectorised range check of arr (N,W) against a parsed check block.

    ``arr`` columns are already selected per block['_cols']. Bounds are expanded
    per column by ``expansion = tol * (max - min)`` where the span is finite;
    infinite-span columns get zero expansion (avoids inf*0 = nan). Returns
    (count, first) — count of out-of-range elements and details of the earliest
    offender in row-major (frame, col) order, or (0, None) if all pass. NaN is
    treated as out-of-range (data quality filter). ``col`` in the detail is the
    local column index within ``arr``.
    """
    mn = block["_min"]                          # (W,)
    mx = block["_max"]                           # (W,)
    span = mx - mn
    # Only finite spans get expanded. Compute tol*span on the finite subset:
    # evaluating it everywhere would hit 0*inf -> NaN on unbounded columns
    # (np.where would discard it, but numpy still warns).
    finite = np.isfinite(span)
    expansion = np.zeros_like(span)
    expansion[finite] = tol * span[finite]
    lo = mn - expansion
    hi = mx + expansion
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:                              # (N,) -> (N,1) defensive
        a = a[:, None]
    out = (a < lo) | (a > hi) | np.isnan(a)      # (N,W) bool; NaN anomalous -> fail
    count = int(out.sum())
    if count == 0:
        return 0, None
    hits = np.argwhere(out)                      # row-major sorted
    r, c = int(hits[0][0]), int(hits[0][1])
    return count, {
        "frame": r, "col": c, "value": float(a[r, c]),
        "lo": float(lo[c]), "hi": float(hi[c]),
        "min": float(mn[c]), "max": float(mx[c]), "tol": float(tol),
    }


def _fmt_reason(dpath: str, detail: dict, names: List[str] | None,
                total: int, n_datasets: int) -> str:
    col = detail["col"]
    col_label = f"col {col}"
    if names is not None and 0 <= col < len(names):
        col_label += f" ({names[col]})"
    return (
        f"data out of range: dataset {dpath!r} {col_label} frame {detail['frame']} "
        f"value={detail['value']:.4f} allowed=[{detail['lo']:.4f}, {detail['hi']:.4f}] "
        f"(min={detail['min']:.4f} max={detail['max']:.4f} tol={detail['tol']:.4f}); "
        f"{total} value(s) out of range across {n_datasets} dataset(s)")


def filter_episode(config: Dict[str, Any], src_h5_path: str,
                   tol: float) -> Tuple[bool, str]:
    """Check every configured source dataset in the source hdf5.

    Returns (ok, reason). ok=True and reason="" when all configured datasets pass.
    A dataset declared in ``checks`` but absent from the source hdf5 fails the
    episode (declared checks are a contract). On out-of-range, reason reports the
    first offender's full detail plus aggregate counts.
    """
    import h5py

    checks = config.get("checks") or {}
    total = 0
    n_bad_datasets = 0
    first_reason = None
    with h5py.File(src_h5_path, "r", locking=False) as f:
        for dpath, block in checks.items():
            if dpath not in f:
                return False, (
                    f"missing source dataset {dpath!r} declared in filter checks")
            cols = block["_cols"]
            arr = f[dpath][:][:, cols]
            count, detail = check_source_dataset(arr, block, tol)
            if count:
                total += count
                n_bad_datasets += 1
                if first_reason is None:
                    first_reason = (dpath, detail, block.get("names"))
    if first_reason is None:
        return True, ""
    dpath, detail, names = first_reason
    return False, _fmt_reason(dpath, detail, names, total, n_bad_datasets)


def load_filter_config(path: str | Path) -> Dict[str, Any]:
    """Load + validate a filter config yaml. Raise ValueError on any error.

    ``length_keys`` must be a non-empty list; ``checks`` (optional) a mapping of
    source hdf5 dataset path -> check block. Each block's width is inferred from
    ``cols`` (if present) else from ``min`` length, and validated via
    ``load_check_block`` (which caches _min/_max/_cols). The source dataset's
    actual column count is re-checked at runtime in filter_episode.
    """
    with open(path, "r", encoding="utf-8") as f:
        c = yaml.safe_load(f)
    if not isinstance(c, dict):
        raise ValueError(f"filter config must be a mapping, got {type(c).__name__}")
    lk = c.get("length_keys")
    if not isinstance(lk, list) or not lk:
        raise ValueError("filter config length_keys must be a non-empty list")
    checks = c.get("checks")
    if checks is None:
        c["checks"] = checks = {}
    if not isinstance(checks, dict):
        raise ValueError(f"filter config checks must be a mapping, got {type(checks).__name__}")
    for dpath, block in checks.items():
        if not isinstance(block, dict):
            raise ValueError(f"check {dpath!r} must be a mapping")
        cols = block.get("cols")
        if cols is not None:
            width = len(cols)
        elif isinstance(block.get("min"), (list, tuple)):
            width = len(block["min"])
        else:
            raise ValueError(f"check {dpath!r}: cannot infer width (need min list or cols)")
        try:
            load_check_block(block, width)
        except ValueError as e:
            raise ValueError(f"check {dpath!r}: {e}") from e
    return c

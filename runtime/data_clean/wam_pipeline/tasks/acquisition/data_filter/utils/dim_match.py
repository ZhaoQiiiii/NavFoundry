"""check-b: action/observation same-name field dimension match (ontology-agnostic).

Every leaf dataset under /actions is paired with the leaf at the same path
relative to the group root under /observations. Missing observation leaf ->
skip the pair (contract: fields absent on the observation side are not checked).
Present -> compare shape[1:] (all dims except the leading frame axis N, which
is globally identical); any mismatch fails the episode.
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def _leaf_shapes(group) -> Dict[str, tuple]:
    """Map each leaf dataset's path (relative to *group*) -> its shape."""
    import h5py

    out: Dict[str, tuple] = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            out[name] = tuple(obj.shape)

    group.visititems(visit)
    return out


def check_action_obs_dims(src_h5_path: str) -> Tuple[bool, str]:
    """Compare shape[1:] of every /actions leaf against the same-relpath
    /observations leaf. Missing observation leaf -> skip. Returns (ok, reason);
    ok=True with reason="" when all present pairs match (or nothing to check).
    Reports the first mismatch's relpath + both full shapes."""
    import h5py

    with h5py.File(src_h5_path, "r", locking=False) as f:
        if "actions" not in f or "observations" not in f:
            return True, ""
        act = _leaf_shapes(f["actions"])
        obs = _leaf_shapes(f["observations"])
    for rel, ashape in act.items():
        if rel not in obs:
            continue  # observation side missing this field -> skip
        oshape = obs[rel]
        if ashape[1:] != oshape[1:]:
            return False, (
                f"dim mismatch: actions/{rel} shape {ashape} vs "
                f"observations/{rel} shape {oshape} "
                f"(compared dims-after-frame-axis {ashape[1:]} != {oshape[1:]})")
    return True, ""

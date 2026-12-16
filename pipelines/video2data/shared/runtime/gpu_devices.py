"""Resolve physical GPU ids, ViPE GPU worker configuration, and free VRAM checks."""
import os
import subprocess
from collections.abc import Mapping

DEFAULT_MIN_FREE_MEMORY_MB = 4096


def _nvidia_smi(query: str, output_format: str = "csv,noheader") -> str:
    command = ["nvidia-smi", f"--query-gpu={query}", f"--format={output_format}"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError("gpu_detection_failed") from error
    if result.returncode:
        raise ValueError("gpu_detection_failed")
    return result.stdout


def _query_gpu_indices() -> list[int]:
    indices = []
    for line in _nvidia_smi("index").splitlines():
        line = line.strip()
        if line:
            if not line.isdigit():
                raise ValueError("gpu_detection_failed")
            indices.append(int(line))
    return indices


def _resolve_gpu_uuids(entries: list[str]) -> list[int]:
    index_by_uuid = {}
    for line in _nvidia_smi("index,uuid").splitlines():
        if not line.strip():
            continue
        index, _, uuid = line.partition(",")
        index, uuid = index.strip(), uuid.strip()
        if not index.isdigit() or not uuid:
            raise ValueError("gpu_detection_failed")
        index_by_uuid[uuid] = int(index)
    try:
        return [index_by_uuid[entry] for entry in entries]
    except KeyError as error:
        raise ValueError("gpu_uuid_unresolved") from error


def detect_gpu_ids(environment: Mapping[str, str] | None = None) -> list[int]:
    """Return physical GPU indices, honoring an explicit CUDA_VISIBLE_DEVICES."""
    environment = os.environ if environment is None else environment
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return _query_gpu_indices()
    entries = [entry.strip() for entry in visible.split(",") if entry.strip()]
    if not entries or entries == ["-1"]:
        return []
    if all(entry.isdigit() for entry in entries):
        return [int(entry) for entry in entries]
    return _resolve_gpu_uuids(entries)


def detect_gpu_memory(environment: Mapping[str, str] | None = None) -> dict[int, dict]:
    """Return ``{index: {"total_mb", "free_mb"}}`` for every physical GPU.

    ``environment`` is accepted for symmetry with :func:`detect_gpu_ids`;
    ``nvidia-smi`` reports physical GPUs regardless of CUDA visibility.
    """
    snapshot = {}
    output = _nvidia_smi("index,memory.total,memory.free", "csv,noheader,nounits")
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3 or not all(field.isdigit() for field in fields):
            raise ValueError("gpu_detection_failed")
        index, total_mb, free_mb = (int(field) for field in fields)
        snapshot[index] = {"total_mb": total_mb, "free_mb": free_mb}
    if not snapshot:
        raise ValueError("gpu_detection_failed")
    return snapshot


def _valid_gpu_id(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _resolve_min_free_memory(vipe_config: dict) -> int:
    required = vipe_config.get("min_free_memory_mb", DEFAULT_MIN_FREE_MEMORY_MB)
    if not _valid_gpu_id(required):
        raise ValueError("invalid_min_free_memory")
    return required


def resolve_vipe_workers(vipe_config: dict) -> int:
    workers = vipe_config.get("workers_per_gpu", 1)
    if not isinstance(workers, int) or isinstance(workers, bool) or workers not in (1, 2):
        raise ValueError("invalid_vipe_workers_per_gpu")
    return workers


def validate_vipe_gpu_config(vipe_config: dict) -> bool:
    """Validate the shape of the ViPE GPU keys without touching the hardware."""
    if "gpus" in vipe_config and "gpu" in vipe_config:
        raise ValueError("ambiguous_vipe_gpu_config")
    if "gpus" in vipe_config:
        gpus = vipe_config["gpus"]
        if not isinstance(gpus, list) or not gpus or not all(_valid_gpu_id(gpu) for gpu in gpus):
            raise ValueError("invalid_vipe_gpus")
        if len(set(gpus)) != len(gpus):
            raise ValueError("duplicate_vipe_gpu")
    if "gpu" in vipe_config and not _valid_gpu_id(vipe_config["gpu"]):
        raise ValueError("invalid_vipe_gpu")
    _resolve_min_free_memory(vipe_config)
    resolve_vipe_workers(vipe_config)
    return True


def resolve_vipe_gpu_ids(vipe_config: dict) -> list[int]:
    """Return the explicitly configured ViPE GPU ids; never auto-selects hardware."""
    validate_vipe_gpu_config(vipe_config)
    if "gpus" in vipe_config:
        return list(vipe_config["gpus"])
    return [vipe_config.get("gpu", 0)]


def validate_gpu_memory(vipe_config: dict,
                        environment: Mapping[str, str] | None = None) -> dict:
    """Fail fast unless every configured GPU has enough free VRAM.

    ``free_mb >= min_free_memory_mb * workers_per_gpu`` is required for every
    requested GPU. A threshold of ``0`` disables the check and returns ``{}``
    without invoking any detection. On success the per-GPU memory snapshot is
    returned in the requested GPU order.
    """
    required = _resolve_min_free_memory(vipe_config)
    if required == 0:
        return {}
    gpu_ids = resolve_vipe_gpu_ids(vipe_config)
    snapshot = detect_gpu_memory(environment)
    missing = [gpu_id for gpu_id in gpu_ids if gpu_id not in snapshot]
    if missing:
        raise ValueError(f"gpu_not_found: {missing}")
    visible = detect_gpu_ids(environment)
    hidden = [gpu_id for gpu_id in gpu_ids if gpu_id not in visible]
    if hidden:
        raise ValueError(f"gpu_not_visible: {hidden}")
    need = required * resolve_vipe_workers(vipe_config)
    for gpu_id in gpu_ids:
        free_mb = snapshot[gpu_id]["free_mb"]
        if free_mb < need:
            raise ValueError(
                f"insufficient_gpu_memory: gpu {gpu_id} has {free_mb} MiB free, "
                f"requires {need} MiB")
    return {gpu_id: snapshot[gpu_id] for gpu_id in gpu_ids}

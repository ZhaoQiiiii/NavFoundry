import subprocess
from types import SimpleNamespace

import pytest

from video2data.shared.runtime.gpu_devices import (
    DEFAULT_MIN_FREE_MEMORY_MB,
    detect_gpu_ids,
    detect_gpu_memory,
    resolve_vipe_gpu_ids,
    resolve_vipe_workers,
    validate_gpu_memory,
    validate_vipe_gpu_config,
)


def test_detect_gpu_ids_from_nvidia_smi(monkeypatch):
    def fake_run(command, **kwargs):
        assert command[:2] == ["nvidia-smi", "--query-gpu=index"]
        return SimpleNamespace(returncode=0, stdout="0\n1\n")

    monkeypatch.setattr("video2data.shared.runtime.gpu_devices.subprocess.run", fake_run)
    assert detect_gpu_ids({}) == [0, 1]


def test_detect_gpu_ids_respects_visible_devices(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("nvidia-smi must not run when CUDA_VISIBLE_DEVICES is set")

    monkeypatch.setattr("video2data.shared.runtime.gpu_devices.subprocess.run", forbidden)
    assert detect_gpu_ids({"CUDA_VISIBLE_DEVICES": "0"}) == [0]
    assert detect_gpu_ids({"CUDA_VISIBLE_DEVICES": "1"}) == [1]
    assert detect_gpu_ids({"CUDA_VISIBLE_DEVICES": ""}) == []
    assert detect_gpu_ids({"CUDA_VISIBLE_DEVICES": "-1"}) == []


def test_detect_gpu_ids_resolves_uuids(monkeypatch):
    def fake_run(command, **kwargs):
        assert "index,uuid" in command[1]
        return SimpleNamespace(returncode=0, stdout="0, GPU-aaa\n1, GPU-bbb\n")

    monkeypatch.setattr("video2data.shared.runtime.gpu_devices.subprocess.run", fake_run)
    assert detect_gpu_ids({"CUDA_VISIBLE_DEVICES": "GPU-bbb"}) == [1]


def test_detect_gpu_ids_reports_missing_nvidia_smi(monkeypatch):
    def fake_run(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr("video2data.shared.runtime.gpu_devices.subprocess.run", fake_run)
    with pytest.raises(ValueError, match="gpu_detection_failed"):
        detect_gpu_ids({})


def test_resolve_vipe_gpu_ids_explicit_and_legacy():
    assert resolve_vipe_gpu_ids({"gpus": [1, 0]}) == [1, 0]
    assert resolve_vipe_gpu_ids({"gpu": 1}) == [1]
    assert resolve_vipe_gpu_ids({}) == [0]
    with pytest.raises(ValueError, match="ambiguous_vipe_gpu_config"):
        resolve_vipe_gpu_ids({"gpu": 0, "gpus": [0]})
    with pytest.raises(ValueError, match="duplicate_vipe_gpu"):
        resolve_vipe_gpu_ids({"gpus": [0, 0]})
    with pytest.raises(ValueError, match="invalid_vipe_gpus"):
        resolve_vipe_gpu_ids({"gpus": []})
    with pytest.raises(ValueError, match="invalid_vipe_gpus"):
        resolve_vipe_gpu_ids({"gpus": "auto"})


def test_resolve_vipe_workers_and_validation():
    assert resolve_vipe_workers({}) == 1
    assert resolve_vipe_workers({"workers_per_gpu": 2}) == 2
    with pytest.raises(ValueError, match="invalid_vipe_workers_per_gpu"):
        resolve_vipe_workers({"workers_per_gpu": 0})
    assert validate_vipe_gpu_config({"gpus": [0, 1], "workers_per_gpu": 1}) is True
    assert validate_vipe_gpu_config({"min_free_memory_mb": 0}) is True
    with pytest.raises(ValueError, match="invalid_vipe_gpus"):
        validate_vipe_gpu_config({"gpus": []})
    with pytest.raises(ValueError, match="invalid_vipe_gpus"):
        validate_vipe_gpu_config({"gpus": "auto"})
    with pytest.raises(ValueError, match="invalid_min_free_memory"):
        validate_vipe_gpu_config({"min_free_memory_mb": -1})


def test_detect_gpu_memory_parses_nvidia_smi(monkeypatch):
    def fake_run(command, **kwargs):
        assert command == ["nvidia-smi", "--query-gpu=index,memory.total,memory.free",
                           "--format=csv,noheader,nounits"]
        return SimpleNamespace(returncode=0, stdout="0, 8192, 7000\n1, 40960, 26105\n")

    monkeypatch.setattr("video2data.shared.runtime.gpu_devices.subprocess.run", fake_run)
    assert detect_gpu_memory({}) == {
        0: {"total_mb": 8192, "free_mb": 7000},
        1: {"total_mb": 40960, "free_mb": 26105},
    }


@pytest.mark.parametrize("failure", ["missing", "timeout", "nonzero", "malformed", "empty"])
def test_detect_gpu_memory_reports_failures(monkeypatch, failure):
    def fake_run(*args, **kwargs):
        if failure == "missing":
            raise FileNotFoundError("nvidia-smi")
        if failure == "timeout":
            raise subprocess.TimeoutExpired("nvidia-smi", 30)
        if failure == "nonzero":
            return SimpleNamespace(returncode=1, stdout="")
        if failure == "malformed":
            return SimpleNamespace(returncode=0, stdout="0, 8192\n")
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr("video2data.shared.runtime.gpu_devices.subprocess.run", fake_run)
    with pytest.raises(ValueError, match="gpu_detection_failed"):
        detect_gpu_memory({})


def fake_hardware(monkeypatch, visible, memory):
    monkeypatch.setattr("video2data.shared.runtime.gpu_devices.detect_gpu_ids",
                        lambda environment=None: visible)
    monkeypatch.setattr("video2data.shared.runtime.gpu_devices.detect_gpu_memory",
                        lambda environment=None: memory)


def test_validate_gpu_memory_fails_fast_on_low_free_memory(monkeypatch):
    fake_hardware(monkeypatch, [0, 1], {
        0: {"total_mb": 8192, "free_mb": 1000},
        1: {"total_mb": 40960, "free_mb": 26105},
    })
    with pytest.raises(ValueError, match="insufficient_gpu_memory"):
        validate_gpu_memory({"gpus": [0, 1], "min_free_memory_mb": 2048})


def test_validate_gpu_memory_multiplies_threshold_by_workers(monkeypatch):
    fake_hardware(monkeypatch, [1], {1: {"total_mb": 40960, "free_mb": 26105}})
    config = {"gpus": [1], "workers_per_gpu": 1, "min_free_memory_mb": 20480}
    assert validate_gpu_memory(config) == {1: {"total_mb": 40960, "free_mb": 26105}}
    config = dict(config, workers_per_gpu=2)
    with pytest.raises(ValueError, match="insufficient_gpu_memory"):
        validate_gpu_memory(config)


def test_validate_gpu_memory_returns_requested_snapshot_in_order(monkeypatch):
    memory = {0: {"total_mb": 8192, "free_mb": 7000},
              1: {"total_mb": 40960, "free_mb": 26105}}
    fake_hardware(monkeypatch, [0, 1], memory)
    snapshot = validate_gpu_memory({"gpus": [1, 0], "min_free_memory_mb": 4096})
    assert snapshot == {1: memory[1], 0: memory[0]}
    assert list(snapshot) == [1, 0]


def test_validate_gpu_memory_uses_default_threshold(monkeypatch):
    assert DEFAULT_MIN_FREE_MEMORY_MB == 4096
    fake_hardware(monkeypatch, [0], {0: {"total_mb": 8192, "free_mb": 4096}})
    assert validate_gpu_memory({"gpus": [0]}) == {0: {"total_mb": 8192, "free_mb": 4096}}
    fake_hardware(monkeypatch, [0], {0: {"total_mb": 8192, "free_mb": 4095}})
    with pytest.raises(ValueError, match="insufficient_gpu_memory"):
        validate_gpu_memory({"gpus": [0]})


def test_validate_gpu_memory_rejects_invisible_and_missing_gpus(monkeypatch):
    memory = {0: {"total_mb": 8192, "free_mb": 7000},
              1: {"total_mb": 40960, "free_mb": 26105}}
    fake_hardware(monkeypatch, [1], memory)
    with pytest.raises(ValueError, match="gpu_not_visible"):
        validate_gpu_memory({"gpus": [0, 1]})
    fake_hardware(monkeypatch, [0, 1], {0: memory[0]})
    with pytest.raises(ValueError, match="gpu_not_found"):
        validate_gpu_memory({"gpus": [0, 1]})


def test_validate_gpu_memory_reports_missing_physical_gpu(monkeypatch):
    # CUDA_VISIBLE_DEVICES is unset, so the visible set comes from nvidia-smi;
    # requesting a GPU that does not exist physically is gpu_not_found, not
    # gpu_not_visible.
    fake_hardware(monkeypatch, [0], {0: {"total_mb": 8192, "free_mb": 7000}})
    with pytest.raises(ValueError, match="gpu_not_found"):
        validate_gpu_memory({"gpus": [0, 1], "min_free_memory_mb": 4096})


def test_validate_gpu_memory_zero_disables_detection(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("GPU detection must not run when the check is disabled")

    monkeypatch.setattr("video2data.shared.runtime.gpu_devices.detect_gpu_ids", forbidden)
    monkeypatch.setattr("video2data.shared.runtime.gpu_devices.detect_gpu_memory", forbidden)
    monkeypatch.setattr("video2data.shared.runtime.gpu_devices.subprocess.run", forbidden)
    assert validate_gpu_memory({"gpus": [0, 1], "min_free_memory_mb": 0}) == {}


@pytest.mark.parametrize("value", [-1, 1.5, True, "4096"])
def test_validate_gpu_memory_rejects_invalid_min_free_memory(value):
    with pytest.raises(ValueError, match="invalid_min_free_memory"):
        validate_gpu_memory({"gpus": [0], "min_free_memory_mb": value})

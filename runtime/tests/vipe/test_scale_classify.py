"""Unit test for the stress-tool's SE3/Sim3 scale classifier (pure, no GPU)."""

import importlib.util
from pathlib import Path

_MOD = Path(__file__).resolve().parent / "stress_test_vipe_memory.py"
_spec = importlib.util.spec_from_file_location("stress_mod", str(_MOD))
stress = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stress)


def test_scales_near_one_classify_se3():
    verdict, stats = stress.classify_scale_consistency([1.001, 0.998, 1.002], tol=0.05)
    assert verdict == "SE3"
    assert abs(stats["mean"] - 1.0) < 0.01
    assert stats["max_dev"] < 0.05


def test_scales_far_from_one_classify_sim3():
    verdict, stats = stress.classify_scale_consistency([1.0, 1.4, 0.7], tol=0.05)
    assert verdict == "Sim3"
    assert stats["max_dev"] >= 0.05


def test_empty_scales_default_se3():
    verdict, stats = stress.classify_scale_consistency([], tol=0.05)
    assert verdict == "SE3"
    assert stats["n"] == 0

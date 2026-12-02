"""Tests for data_filter limit parsing, ratio expansion, and source filtering."""

import math

import h5py
import numpy as np
import pytest
from pathlib import Path

from wam_pipeline.tasks.acquisition.data_filter.utils import limits as L


class TestParseValue:
    def test_bare_number(self):
        assert L.parse_limit_value(3.14) == 3.14
        assert L.parse_limit_value(-2) == -2.0

    def test_inf(self):
        assert L.parse_limit_value(float("inf")) == float("inf")
        assert L.parse_limit_value(float("-inf")) == float("-inf")

    def test_deg_to_radians(self):
        assert L.parse_limit_value("deg(180)") == pytest.approx(math.pi)
        assert L.parse_limit_value("deg(-90)") == pytest.approx(-math.pi / 2)

    def test_rad_passthrough(self):
        assert L.parse_limit_value("rad(3.14)") == pytest.approx(3.14)

    def test_unknown_prefix_raises(self):
        with pytest.raises(ValueError):
            L.parse_limit_value("degree(180)")

    def test_deg_inf_raises(self):
        with pytest.raises(ValueError):
            L.parse_limit_value("deg(inf)")

    def test_bool_raises(self):
        with pytest.raises(ValueError):
            L.parse_limit_value(True)

    def test_garbage_raises(self):
        with pytest.raises(ValueError):
            L.parse_limit_value("deg(abc)")


class TestLoadCheckBlock:
    def test_valid_block_parsed_and_cached(self):
        blk = {"names": ["j0", "j1", "g"],
               "min": ["deg(-180)", -1.0, 0.0],
               "max": ["deg(180)", 1.0, float("inf")]}
        out = L.load_check_block(blk, width=3)
        assert out["_min"][0] == pytest.approx(-math.pi)
        assert out["_max"][0] == pytest.approx(math.pi)
        assert out["_max"][2] == float("inf")
        assert out["_min"].shape == (3,)
        assert out["_min"].dtype == np.float64
        assert out["_cols"] == [0, 1, 2]  # default = all cols

    def test_explicit_cols(self):
        blk = {"cols": [0, 3], "min": [0.0, 0.0], "max": [1.0, 1.0]}
        out = L.load_check_block(blk, width=2)
        assert out["_cols"] == [0, 3]

    def test_missing_min_raises(self):
        with pytest.raises(ValueError):
            L.load_check_block({"max": [1.0]}, width=1)

    def test_min_max_unequal_length_raises(self):
        with pytest.raises(ValueError):
            L.load_check_block({"min": [0, 0], "max": [1]}, width=2)

    def test_width_mismatch_raises(self):
        with pytest.raises(ValueError):
            L.load_check_block({"min": [0, 0], "max": [1, 1]}, width=3)

    def test_cols_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            L.load_check_block(
                {"cols": [0, 1, 2], "min": [0, 0], "max": [1, 1]}, width=2)

    def test_names_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            L.load_check_block(
                {"names": ["a"], "min": [0, 0], "max": [1, 1]}, width=2)

    def test_min_gt_max_raises(self):
        with pytest.raises(ValueError):
            L.load_check_block({"min": [5.0], "max": [1.0]}, width=1)

    def test_deg_inf_raises(self):
        with pytest.raises(ValueError):
            L.load_check_block({"min": ["deg(inf)"], "max": [1.0]}, width=1)


def _blk(mn, mx, cols=None):
    b = {"_min": np.array(mn, float), "_max": np.array(mx, float)}
    b["_cols"] = cols if cols is not None else list(range(len(mn)))
    return b


class TestCheckSourceDataset:
    def test_all_in_range_zero(self):
        arr = np.array([[0.0, 0.0], [0.5, -0.5]])
        cnt, first = L.check_source_dataset(arr, _blk([-1, -1], [1, 1]), 0.0)
        assert cnt == 0 and first is None

    def test_tol_zero_is_strict(self):
        arr = np.array([[1.0001]])  # just over max=1 with tol=0
        cnt, _ = L.check_source_dataset(arr, _blk([0], [1]), 0.0)
        assert cnt == 1

    def test_ratio_expands_range(self):
        # min=0,max=2,tol=0.5 -> span=2, expansion=1 -> accept [-1, 3]
        blk = _blk([0], [2])
        assert L.check_source_dataset(np.array([[-1.0]]), blk, 0.5)[0] == 0
        assert L.check_source_dataset(np.array([[3.0]]), blk, 0.5)[0] == 0
        assert L.check_source_dataset(np.array([[-1.01]]), blk, 0.5)[0] == 1
        assert L.check_source_dataset(np.array([[3.01]]), blk, 0.5)[0] == 1

    def test_inf_column_no_expansion(self):
        # inf span -> expansion 0 (not nan); still unbounded -> always pass
        arr = np.array([[1e9, -1e9]])
        blk = _blk([float("-inf"), float("-inf")], [float("inf"), float("inf")])
        cnt, _ = L.check_source_dataset(arr, blk, 0.5)
        assert cnt == 0

    def test_half_infinite_column(self):
        # min=0,max=inf,tol=0.5 -> span=inf -> expansion 0; lower bound 0 stays
        blk = _blk([0.0], [float("inf")])
        assert L.check_source_dataset(np.array([[-0.1]]), blk, 0.5)[0] == 1
        assert L.check_source_dataset(np.array([[1e9]]), blk, 0.5)[0] == 0

    def test_nan_is_out_of_range(self):
        arr = np.array([[np.nan]])
        cnt, first = L.check_source_dataset(arr, _blk([-1], [1]), 0.0)
        assert cnt == 1 and math.isnan(first["value"])

    def test_first_row_major(self):
        arr = np.array([[0.0, 9.0], [9.0, 9.0]])
        cnt, first = L.check_source_dataset(arr, _blk([-1, -1], [1, 1]), 0.0)
        assert cnt == 3 and first["frame"] == 0 and first["col"] == 1

    def test_detail_reports_original_min_max_and_tol(self):
        blk = _blk([0], [2])
        _, first = L.check_source_dataset(np.array([[5.0]]), blk, 0.5)
        assert first["min"] == 0.0 and first["max"] == 2.0
        assert first["tol"] == 0.5
        assert first["lo"] == -1.0 and first["hi"] == 3.0


def _write_src(path: Path, data: dict) -> None:
    with h5py.File(path, "w") as f:
        for k, v in data.items():
            f.create_dataset(k, data=np.asarray(v, dtype="float32"))


def _config(checks: dict, length_keys=None) -> dict:
    # checks: {src_path: parsed_block_dict (with _min/_max/_cols)}
    return {"length_keys": length_keys or list(checks),
            "checks": checks}


class TestFilterEpisode:
    def test_all_pass_ok_true(self, tmp_path: Path):
        h5 = tmp_path / "e.hdf5"
        _write_src(h5, {"/observations/qpos": np.zeros((4, 2))})
        cfg = _config({"/observations/qpos": _blk([-1, -1], [1, 1])})
        ok, reason = L.filter_episode(cfg, str(h5), 0.0)
        assert ok is True and reason == ""

    def test_out_of_range_ok_false_with_details(self, tmp_path: Path):
        h5 = tmp_path / "e.hdf5"
        arr = np.zeros((4, 2)); arr[2, 1] = 5.0
        _write_src(h5, {"/observations/qpos": arr})
        blk = _blk([-1, -1], [1, 1]); blk["names"] = ["j0", "j1"]
        cfg = _config({"/observations/qpos": blk})
        ok, reason = L.filter_episode(cfg, str(h5), 0.0)
        assert ok is False
        assert "/observations/qpos" in reason
        assert "frame 2" in reason
        assert "j1" in reason
        assert "out of range" in reason

    def test_missing_check_dataset_is_invalid(self, tmp_path: Path):
        h5 = tmp_path / "e.hdf5"
        _write_src(h5, {"/observations/qpos": np.zeros((4, 2))})
        cfg = _config({"/observations/absent": _blk([-1], [1])})
        ok, reason = L.filter_episode(cfg, str(h5), 0.0)
        assert ok is False and "absent" in reason

    def test_inf_placeholder_always_ok(self, tmp_path: Path):
        h5 = tmp_path / "e.hdf5"
        _write_src(h5, {"/observations/qpos": np.full((4, 2), 1e9)})
        cfg = _config({"/observations/qpos":
                       _blk([float("-inf")] * 2, [float("inf")] * 2)})
        ok, reason = L.filter_episode(cfg, str(h5), 0.5)
        assert ok is True and reason == ""

    def test_cols_selection(self, tmp_path: Path):
        h5 = tmp_path / "e.hdf5"
        arr = np.zeros((3, 4)); arr[0, 0] = 9.0   # col 0 out; but we only check col 3
        _write_src(h5, {"/observations/gripper": arr})
        blk = _blk([0.0], [1.0], cols=[3])
        cfg = _config({"/observations/gripper": blk})
        ok, _ = L.filter_episode(cfg, str(h5), 0.0)
        assert ok is True  # col 0 anomaly ignored, col 3 is 0 (in range)


class TestLoadFilterConfig:
    def _yaml(self, tmp_path, obj):
        import yaml
        p = tmp_path / "f.yaml"; p.write_text(yaml.safe_dump(obj))
        return p

    def test_valid_config(self, tmp_path: Path):
        cfg = {"ontology": "test",
               "length_keys": ["/observations/qpos"],
               "checks": {"/observations/qpos": {
                   "names": ["j0", "j1"],
                   "min": ["deg(-180)", 0.0], "max": ["deg(180)", 0.1]}}}
        loaded = L.load_filter_config(self._yaml(tmp_path, cfg))
        blk = loaded["checks"]["/observations/qpos"]
        assert blk["_min"][0] == pytest.approx(-math.pi)
        assert blk["_cols"] == [0, 1]

    def test_empty_length_keys_raises(self, tmp_path: Path):
        cfg = {"length_keys": [], "checks": {}}
        with pytest.raises(ValueError):
            L.load_filter_config(self._yaml(tmp_path, cfg))

    def test_checks_not_dict_raises(self, tmp_path: Path):
        cfg = {"length_keys": ["/a"], "checks": [1, 2]}
        with pytest.raises(ValueError):
            L.load_filter_config(self._yaml(tmp_path, cfg))

    def test_bad_check_block_raises(self, tmp_path: Path):
        cfg = {"length_keys": ["/a"],
               "checks": {"/a": {"min": [0, 0], "max": [1]}}}  # unequal length
        with pytest.raises(ValueError):
            L.load_filter_config(self._yaml(tmp_path, cfg))

    def test_empty_checks_ok(self, tmp_path: Path):
        cfg = {"length_keys": ["/a"], "checks": {}}
        loaded = L.load_filter_config(self._yaml(tmp_path, cfg))
        assert loaded["checks"] == {}

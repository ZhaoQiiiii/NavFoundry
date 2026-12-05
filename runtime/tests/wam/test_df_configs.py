"""Every shipped data_filter config must pass load_filter_config validation."""

import math
from pathlib import Path

import pytest

from wam_pipeline.tasks.acquisition.data_filter.utils.limits import load_filter_config

CONFIG_DIR = Path(__file__).resolve().parents[2] / "wam_pipeline/tasks/acquisition/data_filter/configs"
CONFIGS = ["agilex.yaml", "umi.yaml", "ti5.yaml", "ubt.yaml"]


def test_config_paths_do_not_depend_on_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in CONFIGS:
        assert load_filter_config(CONFIG_DIR / name)["checks"]


@pytest.mark.parametrize("name", CONFIGS)
def test_config_loads_and_validates(name):
    c = load_filter_config(CONFIG_DIR / name)
    assert c["length_keys"]
    assert isinstance(c["checks"], dict)
    for dpath, blk in c["checks"].items():
        assert blk["_min"].shape == blk["_max"].shape
        assert len(blk["_cols"]) == blk["_min"].shape[0]


def test_agilex_qpos_values():
    # v1.0 nested layout: arms are 6-DoF (J1-J6); the gripper is its own dataset.
    c = load_filter_config(CONFIG_DIR / "agilex.yaml")
    blk = c["checks"]["/observations/qpos/left_arm"]
    assert blk["_min"].shape == (6,)
    assert blk["_min"][0] == pytest.approx(-154 * math.pi / 180)
    assert blk["_max"][0] == pytest.approx(154 * math.pi / 180)
    grip = c["checks"]["/observations/gripper/left_gripper"]
    assert grip["_min"][0] == 0.0 and grip["_max"][0] == pytest.approx(0.1)


def test_agilex_checks_actions_and_observations():
    c = load_filter_config(CONFIG_DIR / "agilex.yaml")
    for dpath in ("/observations/qpos/left_arm", "/observations/qpos/right_arm",
                  "/observations/gripper/left_gripper",
                  "/actions/qpos/left_arm", "/actions/gripper/left_gripper"):
        assert dpath in c["checks"]
    # no flat legacy keys remain
    assert "/observations/qpos" not in c["checks"]
    assert "/action" not in c["checks"]


def test_agilex_non_qpos_unbounded():
    """eef_pose / effort / qvel are declared but never out of range."""
    c = load_filter_config(CONFIG_DIR / "agilex.yaml")
    for dpath in ("/observations/eef_pose/left_eef", "/observations/effort/left_arm",
                  "/observations/qvel/left_arm", "/actions/eef_pose/left_eef"):
        blk = c["checks"][dpath]
        assert all(x == -math.inf for x in blk["_min"])
        assert all(x == math.inf for x in blk["_max"])


def test_umi_inf_placeholder():
    c = load_filter_config(CONFIG_DIR / "umi.yaml")
    assert c["checks"]  # non-empty (placeholder present)
    for blk in c["checks"].values():
        assert all(x == -math.inf for x in blk["_min"])
        assert all(x == math.inf for x in blk["_max"])


def test_ubt_obs_gripper_pos_bounded():
    # ubt gripper is checked on its single pos column (metres).
    c = load_filter_config(CONFIG_DIR / "ubt.yaml")
    blk = c["checks"]["/observations/gripper/left_gripper"]
    assert blk["_min"].shape == (1,)
    assert blk["_min"][0] == 0.0 and blk["_max"][0] == pytest.approx(0.05)

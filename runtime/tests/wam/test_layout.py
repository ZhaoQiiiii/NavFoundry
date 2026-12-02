"""Tests for wam layout.episode_key + per-episode delivery paths."""

from pathlib import Path

import pytest

from wam_pipeline.common.data_io import layout


class TestEpisodeKey:
    def test_returns_episode_id(self):
        assert layout.episode_key({"episode_id": "MD_x_1", "id": 3}) == "MD_x_1"

    def test_missing_episode_id_raises(self):
        with pytest.raises(ValueError):
            layout.episode_key({"id": 3})

    def test_empty_episode_id_raises(self):
        with pytest.raises(ValueError):
            layout.episode_key({"episode_id": ""})


_ITEM = {"episode_id": "ep1",
         "episode_link": "tos://manifold-obs/collect_data/cobot_magic/flip_11_8/260714/episode_221/"}


class TestDeliveryRelDir:
    def test_last_three_segments(self):
        assert layout.delivery_rel_dir(_ITEM) == Path("flip_11_8/260714/episode_221")

    def test_no_tos_scheme(self):
        item = {"episode_link": "/a/b/task/sess/episode_3"}
        assert layout.delivery_rel_dir(item) == Path("task/sess/episode_3")

    def test_short_link_raises(self):
        with pytest.raises(ValueError):
            layout.delivery_rel_dir({"episode_link": "tos://only/two"})

    def test_missing_link_raises(self):
        with pytest.raises(ValueError):
            layout.delivery_rel_dir({"episode_id": "ep1"})


class TestDeliveryPaths:
    def test_episode_data_dir(self):
        assert layout.episode_data_dir(Path("/o"), _ITEM) == Path("/o/flip_11_8/260714/episode_221")

    def test_delivery_json_path(self):
        assert layout.delivery_json_path(Path("/o"), _ITEM) == \
            Path("/o/flip_11_8/260714/episode_221/episode.json")

    def test_delivery_hdf5_path(self):
        assert layout.delivery_hdf5_path(Path("/o"), _ITEM) == \
            Path("/o/flip_11_8/260714/episode_221/episode.hdf5")

    def test_info_and_summary_flat(self):
        assert layout.info_dir(Path("/o")) == Path("/o/log/info")
        assert layout.summary_dir(Path("/o")) == Path("/o/log/summary")
        assert layout.temp_dir(Path("/o")) == Path("/o/temp")

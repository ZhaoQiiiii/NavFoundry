"""Data-filter operator: source episode -> validity json (no hdf5).

Runs before the format-convert operator. Reads the source episode.hdf5, range-
checks every configured source dataset against the per-ontology filter config
(bounds expanded by a global ratio ``data_range_tol``), and marks the whole
episode invalid on any out-of-range / NaN value. Emits only a delivery json
carrying episode_id + is_valid; downstream convert skips invalid episodes via
the DataLoader gate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from wam_pipeline.core.base_task import BaseTask
from wam_pipeline.common import DataSaver, layout
from wam_pipeline.tasks.acquisition.data_filter.utils.limits import (
    load_filter_config, filter_episode,
)
from wam_pipeline.tasks.acquisition.data_filter.utils.dim_match import (
    check_action_obs_dims,
)


class DataFilterTask(BaseTask):
    def __init__(self, input_path: Any, output_path: Path, **kwargs: Any) -> None:
        self._input_path = input_path
        self._output_path = Path(output_path)
        super().__init__(name="data_filter", config=kwargs)
        # Delivery keeps only episode_id from the source record (the identity);
        # the filter adds only is_valid. No episode_file here — the convert
        # operator fills that in later on the same delivery json.
        self.saver = DataSaver(self.output_path, info_section="acquisition_info")

    # Directory holding the per-ontology filter configs (configs/<ontology>.yaml).
    _CONFIG_DIR = Path(__file__).parent / "configs"

    def build_task(self) -> None:
        self.input_path = self._input_path
        self.output_path = self._output_path
        ontology = self.config.get("ontology")
        if not ontology:
            raise ValueError("data_filter requires 'ontology' (本体 name; "
                             "loads configs/<ontology>.yaml)")
        cfg_path = self._CONFIG_DIR / f"{ontology}.yaml"
        if not cfg_path.is_file():
            available = sorted(p.stem for p in self._CONFIG_DIR.glob("*.yaml"))
            raise ValueError(
                f"unknown ontology {ontology!r}: no {cfg_path.name} in configs. "
                f"Available: {available}")
        # Global ratio applied to every column band: expansion = tol*(max-min).
        tol = self.config.get("data_range_tol", 0.0)
        if not isinstance(tol, (int, float)) or isinstance(tol, bool) or tol < 0:
            raise ValueError(
                f"data_range_tol must be a number >= 0, got {tol!r}")
        self._config = load_filter_config(cfg_path)
        self.data_range_tol = float(tol)
        self.params["ontology"] = ontology            # survive worker re-init
        self.params["data_range_tol"] = float(tol)

    def _episode_dir(self, item: dict) -> Path:
        # tos is mounted at root: strip tos:// and resolve under "/".
        link = item.get("episode_link", "")
        rel = link[len("tos://"):] if link.startswith("tos://") else link
        return Path("/") / rel.lstrip("/")

    def process_once(self, item: dict) -> Any:
        ep_dir = self._episode_dir(item)
        src_h5 = ep_dir / "episode.hdf5"
        episode_id = layout.episode_key(item)
        if not src_h5.is_file():
            self.saver.save_info(item, self.name, {},
                                 is_valid=False,
                                 invalid_reason=f"missing episode.hdf5: {src_h5}")
            self.saver.save_result(item, is_valid=False)
            return None

        try:
            ok, reason = filter_episode(self._config, str(src_h5), self.data_range_tol)
        except Exception as e:  # noqa: BLE001 - degrade this episode
            self.logger.warning("data_filter check-a failed for %s: %s", episode_id, e)
            self.saver.save_info(item, self.name, {},
                                 is_valid=False, invalid_reason=str(e))
            self.saver.save_result(item, is_valid=False)
            return None

        # check-b: action/observation same-name field dim match (structural).
        if ok:
            try:
                ok, reason = check_action_obs_dims(str(src_h5))
            except Exception as e:  # noqa: BLE001 - degrade this episode
                self.logger.warning(
                    "data_filter check-b failed for %s: %s", episode_id, e)
                self.saver.save_info(item, self.name, {},
                                     is_valid=False, invalid_reason=str(e))
                self.saver.save_result(item, is_valid=False)
                return None

        if not ok:
            self.logger.warning(
                "data_filter rejected %s: %s", episode_id, reason)
        self.saver.save_info(item, self.name, {},
                             is_valid=ok, invalid_reason="" if ok else reason)
        self.saver.save_result(item, is_valid=ok)
        return item if ok else None

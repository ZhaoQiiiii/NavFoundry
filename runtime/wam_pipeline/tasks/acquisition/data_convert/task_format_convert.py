"""Data-convert operator: source v1.0 episode → training hdf5.

Ontology-agnostic. Copies the source low-dim tree verbatim and encodes each
mp4 declared in the source /metadata/cameras into observations/camera/<cam>.
Conversion is delegated to utils/hdf5_copy. The delivery json carries no
episode_info: every meta field already lives in the source hdf5 (root attrs +
/metadata), so duplicating it would be redundant.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from wam_pipeline.core.base_task import BaseTask
from wam_pipeline.common import DataSaver, layout
from wam_pipeline.tasks.acquisition.data_convert.utils import hdf5_copy


class FormatConvertTask(BaseTask):
    def __init__(self, input_path: Any, output_path: Path, **kwargs: Any) -> None:
        self._input_path = input_path
        self._output_path = Path(output_path)
        super().__init__(name="format_convert", config=kwargs)
        # Delivery keeps only episode_id from the source record; all other
        # ingest metadata is dropped (DataSaver default keep_fields).
        self.saver = DataSaver(self.output_path, info_section="acquisition_info")

    def build_task(self) -> None:
        self.input_path = self._input_path
        self.output_path = self._output_path
        # Generic conversion params (no per-ontology config anymore).
        self.trim = self.config.get("trim", "tail")
        self.max_extra_frames = int(self.config.get("max_extra_frames", 1))
        self.jpeg_quality = int(self.config.get("jpeg_quality", 95))
        # Survive worker re-init.
        self.params["trim"] = self.trim
        self.params["max_extra_frames"] = self.max_extra_frames
        self.params["jpeg_quality"] = self.jpeg_quality

    def _episode_dir(self, item: dict) -> Path:
        # tos is mounted at root: strip tos:// and resolve under "/".
        link = item.get("episode_link", "")
        rel = link[len("tos://"):] if link.startswith("tos://") else link
        return Path("/") / rel.lstrip("/")

    def process_once(self, item: dict) -> Any:
        ep_dir = self._episode_dir(item)
        src_h5 = ep_dir / "episode.hdf5"
        if not src_h5.is_file():
            self.saver.save_info(item, self.name, {"converted": False},
                                 is_valid=False, invalid_reason=f"missing episode.hdf5: {src_h5}")
            self.saver.save_result(item, is_valid=False)
            return None

        episode_id = layout.episode_key(item)
        out_h5 = layout.delivery_hdf5_path(self.output_path, item)
        try:
            frames = hdf5_copy.convert(
                str(src_h5), str(ep_dir), str(out_h5),
                trim=self.params.get("trim", "tail"),
                max_extra_frames=int(self.params.get("max_extra_frames", 1)),
                jpeg_quality=int(self.params.get("jpeg_quality", 95)))
        except Exception as e:  # noqa: BLE001 - degrade this episode
            self.logger.warning("format_convert failed for %s: %s", episode_id, e)
            self.saver.save_info(item, self.name, {"converted": False},
                                 is_valid=False, invalid_reason=str(e))
            self.saver.save_result(item, is_valid=False)
            return None

        self.saver.save_result(
            item, {"episode_file": str(out_h5)}, is_valid=True)
        self.saver.save_info(item, self.name,
                             {"converted": True, "frames": frames},
                             is_valid=True)
        return item

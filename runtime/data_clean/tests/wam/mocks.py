"""Shared mock utilities for wam_pipeline tests (episode_id keyed)."""

import json
from pathlib import Path
from typing import Any

from wam_pipeline.common import DataSaver
from wam_pipeline.core.base_task import BaseTask


class MockData:
    @staticmethod
    def items(n: int = 10, *, qc_pass: bool = True) -> list[dict[str, Any]]:
        tags = [{"category": "采检", "tag": "通过"}] if qc_pass else []
        # episode_link's last 3 segments drive the source-mirroring delivery dir.
        return [{"episode_id": f"ep{i}", "id": i, "tags": list(tags),
                 "episode_link": f"tos://manifold-obs/task/sess/episode_{i}"}
                for i in range(n)]

    @staticmethod
    def write(items: list[dict], path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(items, indent=2))
        return path


class MockTask(BaseTask):
    """Configurable BaseTask subclass for wam tests."""

    def __init__(
        self,
        input_path: str = "/tmp/dummy.json",
        output_path: str = "/tmp/dummy_out",
        _process_mode: str = "success",
        _saver_section: str | None = None,
        _task_name: str = "mock",
        num_workers: int = 1,
        device: str = "cpu",
        workers_per_gpu: int = 1,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> None:
        self._input_path = input_path
        self._output_path = Path(output_path)
        config = dict(kwargs)
        config["runtime"] = {"num_workers": num_workers, "device": device,
                             "workers_per_gpu": workers_per_gpu, "overwrite": overwrite}
        config["_task_name"] = _task_name
        config["_saver_section"] = _saver_section
        config["_process_mode"] = _process_mode
        super().__init__(name=_task_name, config=config)
        self.params["_task_name"] = _task_name
        self.params["_saver_section"] = _saver_section
        self.params["_process_mode"] = _process_mode
        if _saver_section is not None:
            self.saver = DataSaver(self.output_path, info_section=_saver_section)

    def build_task(self) -> None:
        self.input_path = self._input_path
        self.output_path = self._output_path

    def process_once(self, item: dict) -> Any:
        name = self.params["_task_name"]
        if self.params["_process_mode"] == "fail":
            raise RuntimeError(f"Mock failure for {name}")
        self.saver.save_info(item, name, {"processed": True, "item_id": item.get("id")},
                             is_valid=True)
        self.saver.save_result(item, is_valid=True)
        if self.params["_process_mode"] == "skip":
            return None
        return item

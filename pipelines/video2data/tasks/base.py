from pathlib import Path
from video2data.common.base.base_task import BaseTask


class DroneTask(BaseTask):
    """Existing Task contract, single-process execution inside a Ray chunk."""

    def __init__(self, name, function, output_path):
        self.function = function
        super().__init__(name, config={"output_path": str(output_path), "runtime": {
            "num_workers": 1, "device": "cpu", "workers_per_gpu": 0, "overwrite": False}})

    def build_task(self):
        self.output_path = Path(self.config["output_path"])

    def process_once(self, item):
        return self.function(item)

    def run(self, item):
        return self.process_once(item)


class DataError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)

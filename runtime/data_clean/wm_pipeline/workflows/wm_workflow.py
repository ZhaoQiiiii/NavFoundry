import argparse
import importlib.util
from pathlib import Path

from core.base_workflow import BaseWorkflow
from core.base_task import BaseTask
from wm_pipeline.tasks import *

# Maps a task *class name* to its BaseTask class. Each task config binds to its
# operator via a required ``type="ClassName"`` field; add new operators here to
# make them runnable from a config file.
TASK_TYPES: dict[str, type[BaseTask]] = {
    "FormatConvertTask": FormatConvertTask,
    "LocomotionCaptionTask": LocomotionCaptionTask,
    "ManipulationCaptionTask": ManipulationCaptionTask,
    "FixedClipTask": FixedClipTask,
    "VipeTask": VipeTask,
}


class Stage1Workflow(BaseWorkflow):
    def __init__(self, config=None, config_path=None):
        name = (config or {}).get("name") or "stage1_workflow"
        super().__init__(name=name, config=config, config_path=config_path)

    def build_workflow(self):
        input_path = Path(self.config["data"]["input_path"])
        output_path = Path(self.config["data"]["output_path"])

        # Instantiate one task per entry in config["tasks"], in declared order,
        # dispatching on each entry's required ``type`` (the operator class name).
        for task_key, task_cfg in self.config["tasks"].items():
            cfg = dict(task_cfg or {})
            type_name = cfg.pop("type", None)
            if not type_name:
                raise ValueError(
                    f"Task {task_key!r} is missing the required 'type' field "
                    f"(operator class name). Available: {sorted(TASK_TYPES)}"
                )
            task_class = TASK_TYPES.get(type_name)
            if task_class is None:
                raise ValueError(
                    f"Unknown task type {type_name!r} for task {task_key!r}. "
                    f"Available: {sorted(TASK_TYPES)}"
                )
            task = task_class(
                input_path=input_path,
                output_path=output_path,
                **cfg,
            )
            self.add_task(task)

    def run_tasks(self, *args, **kwargs):
        for task in self.tasks:
            task.run()
            self.logger.info(task.info())


def load_config(config_path: str | None) -> tuple[dict, str]:
    """Load a workflow config and return ``(config, config_path)``.

    When *config_path* is given the module at that path is imported and its
    ``workflow`` dict returned. Otherwise the built-in ``wm_config`` is used and
    its own module file path is returned so it can be snapshotted.
    """
    if config_path:
        path = Path(config_path)
        spec = importlib.util.spec_from_file_location("workflow_config", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.workflow, str(path)

    from wm_pipeline.configs import wm_config

    return wm_config.workflow, wm_config.__file__


def args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = args_parser()
    workflow_config, workflow_config_path = load_config(args.config)
    workflow = Stage1Workflow(config=workflow_config, config_path=workflow_config_path)
    workflow.build_workflow()
    workflow.run()
    print(workflow.info())

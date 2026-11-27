import argparse
import importlib.util
from pathlib import Path

from wam_pipeline.core.base_workflow import BaseWorkflow
from wam_pipeline.core.base_task import BaseTask
from wam_pipeline.tasks import *

# Maps a task *class name* to its BaseTask class. Each task config binds to its
# operator via a required ``type="ClassName"`` field; add new operators here to
# make them runnable from a config file. Empty until wam operators land.
TASK_TYPES: dict[str, type[BaseTask]] = {
    "FormatConvertTask": FormatConvertTask,
    "DataFilterTask": DataFilterTask,
}


class WamWorkflow(BaseWorkflow):
    def __init__(self, config=None, config_path=None):
        name = (config or {}).get("name") or "wam_workflow"
        super().__init__(name=name, config=config, config_path=config_path)

    def build_workflow(self):
        # input_path may be a single path or a list of paths; the latter are
        # merged (deduped by episode_id) into one processing stream. Passed
        # through as-is — the task/DataLoader handle both forms.
        input_path = self.config["data"]["input_path"]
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
    ``workflow`` dict returned. Otherwise the built-in ``wam_config`` is used and
    its own module file path is returned so it can be snapshotted.
    """
    if config_path:
        path = Path(config_path)
        spec = importlib.util.spec_from_file_location("workflow_config", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.workflow, str(path)

    from wam_pipeline.configs import wam_config

    return wam_config.workflow, wam_config.__file__


def args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = args_parser()
    workflow_config, workflow_config_path = load_config(args.config)
    workflow = WamWorkflow(config=workflow_config, config_path=workflow_config_path)
    workflow.build_workflow()
    workflow.run()
    print(workflow.info())

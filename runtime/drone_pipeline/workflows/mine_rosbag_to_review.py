"""Compatibility import; implementation lives in the responsibility directory."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module('drone_pipeline.workflows.mine_rosbag_to_dataset.workflow')

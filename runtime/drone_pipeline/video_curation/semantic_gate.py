"""Compatibility import; implementation lives in the responsibility directory."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module('drone_pipeline.tasks.annotation.task_annotate.semantic_gate')

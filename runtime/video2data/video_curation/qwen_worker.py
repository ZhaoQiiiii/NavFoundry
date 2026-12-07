"""Compatibility import; implementation lives in the responsibility directory."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module('video2data.deploy.models.qwen_worker')

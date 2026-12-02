"""数据处理的发布和回查入口无需加载网页后端。"""
import os
from pathlib import Path
import subprocess
import sys


def test_publication_and_workflow_import_without_web_backend(tmp_path):
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
    result = subprocess.run([
        sys.executable, '-c',
        'import sys; from drone_pipeline.publication import load_publication, trace, review, publish_revision; '
        'from drone_pipeline.workflows.web_video_to_dataset.workflow import Workflow; '
        'assert not any(name == "web" or name.startswith("web.") for name in sys.modules)',
    ], cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr

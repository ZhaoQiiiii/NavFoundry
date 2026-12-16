"""数据处理的发布和回查入口无需加载网页后端。"""
import os
from pathlib import Path
import subprocess
import sys


def test_workflow_import_without_web_backend(tmp_path):
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[4])
    result = subprocess.run([
        sys.executable, '-c',
        'import sys; from video2data.core.pipeline.workflow import Workflow; '
        'assert not any(name == "video2data.core.web" or '
        'name.startswith("video2data.core.web.") or '
        'name == "web" or name.startswith("web.") '
        'for name in sys.modules)',
    ], cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_sequence_contract_import_is_independent(tmp_path):
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[4])
    result = subprocess.run([
        sys.executable, '-c',
        'import sys\n'
        'from video2data.shared.contracts.sequence_bundle import build_sequence_identity\n'
        'assert callable(build_sequence_identity)\n'
        'for prefix in ("video2data.core.export", "video2data.core.pipeline.workflow",\n'
        '               "video2data.core.web", "torch", "vipe"):\n'
        '    assert not any(name == prefix or name.startswith(prefix + ".")\n'
        '                   for name in sys.modules)\n',
    ], cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_sequence_snapshot_import_is_independent(tmp_path):
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[4])
    result = subprocess.run([
        sys.executable, '-c',
        'import sys\n'
        'from video2data.core.export.snapshot import managed_run_snapshot\n'
        'assert callable(managed_run_snapshot)\n'
        'for prefix in ("video2data.core.pipeline.workflow", "video2data.core.web",\n'
        '               "video2data.core.stages.vipe.vipe", "torch", "vipe"):\n'
        '    assert not any(name == prefix or name.startswith(prefix + ".")\n'
        '                   for name in sys.modules)\n',
    ], cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_verify_import_does_not_load_workflow_or_writer(tmp_path):
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[4])
    code = (
        'import sys\n'
        'from video2data.core.verify import video, sequence_bundle\n'
        'assert callable(video.sequence_run_verification)\n'
        'assert callable(video.independent_vipe_check)\n'
        'assert callable(video.validate_quality_refinement)\n'
        'assert callable(sequence_bundle.verify_sequence_dataset)\n'
        'for prefix in ("video2data.core.pipeline.workflow", "video2data.core.export",\n'
        '               "video2data.core.web", "video2data.shared.inference",\n'
        '               "torch", "vipe"):\n'
        '    assert not any(name == prefix or name.startswith(prefix + ".")\n'
        '                   for name in sys.modules)\n'
    )
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path,
                            env=environment, capture_output=True, text=True,
                            timeout=30)
    assert result.returncode == 0, result.stderr


def test_workflow_import_does_not_load_legacy_loader_or_workers(tmp_path):
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[4])
    code = (
        'import sys\n'
        'from video2data.core.pipeline.workflow import Workflow\n'
        'assert callable(Workflow)\n'
        'for prefix in ("video2data.shared.io.data_loader",\n'
        '               "video2data.shared.io.data_saver",\n'
        '               "video2data.shared.io.layout",\n'
        '               "video2data.shared.parallel",\n'
        '               "video2data.shared.base.base_task",\n'
        '               "video2data.shared.base.base_workflow"):\n'
        '    assert not any(name == prefix or name.startswith(prefix + ".")\n'
        '                   for name in sys.modules), prefix\n'
    )
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path,
                            env=environment, capture_output=True, text=True,
                            timeout=30)
    assert result.returncode == 0, result.stderr


def test_workflow_import_keeps_object_storage_unwired(tmp_path):
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[4])
    code = (
        'import sys\n'
        'from video2data.core.pipeline.workflow import Workflow\n'
        'from video2data.core.export import snapshot\n'
        'assert "video2data.shared.storage.objects" not in sys.modules\n'
    )
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path,
                            env=environment, capture_output=True, text=True,
                            timeout=30)
    assert result.returncode == 0, result.stderr

import subprocess
import uuid
from pathlib import Path

import pytest

from video2data.shared.storage.local import sha256
from video2data.core.stages.quality import DEFAULTS


@pytest.fixture
def config(tmp_path):
    source = tmp_path / "input.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
         "testsrc2=size=160x96:rate=10:duration=2.3",
         "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", str(source)],
        check=True)
    return dict(
        root=str(tmp_path / "output"),
        namespace="wfzf_curation_test_" + uuid.uuid4().hex,
        lineage_endpoint="http://127.0.0.1:9",
        gpu_enabled=False,
        parameters=DEFAULTS | {"max_seconds": 1},
        qwen=dict(endpoint="http://127.0.0.1:18114/v1/chat/completions",
                  model="Qwen/Qwen3.5-9B", revision=None, weights_manifest=None),
        vipe=dict(commit=None, weights_manifest=None),
        inputs=[dict(sample_id="test_video", kind="generated",
                     path=str(source), sha256=sha256(source))])

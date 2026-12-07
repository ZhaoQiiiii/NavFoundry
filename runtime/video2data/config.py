from dataclasses import dataclass, asdict, field
import os
from pathlib import Path
import re
import shutil
import subprocess

import yaml

from video2data.common.lineage.client import safe_endpoint
from video2data.common.storage.local import local_path


@dataclass(frozen=True)
class Config:
    root: Path
    source: Path
    expected_sha256: str | None = None
    endpoint: str = "http://127.0.0.1:15000"
    namespace: str = "wfzf_local"
    topic: str = ""
    max_frames: int = 48
    stride: int = 10
    span: float = 40
    grid: int = 256
    chunk_size: int = 24
    concurrency: int = 2
    executor: str = "ray"
    preview_fps: int = 10
    schema_base_url: str = "http://127.0.0.1:8097/schemas"
    expected_mount: str | None = None
    expected_mount_source: str | None = None
    acquisition_complete: bool = False
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    # Opt-in delivery target (file:// or tos://); leaf must be the run UUID.
    # Not part of parameters(): delivery never changes processing identity.
    delivery_base_uri: str | None = None
    tos_endpoint: str | None = None
    tos_region: str | None = None
    stages: dict = field(default_factory=lambda: {"alignment": False, "segmentation": False, "annotation": False})

    @classmethod
    def load(cls, filename):
        data = yaml.safe_load(Path(filename).read_text())
        data["root"] = local_path(data["root"])
        source = Path(data["source"]).expanduser()
        if source.is_symlink():
            raise ValueError("source_symlink_not_allowed")
        data["source"] = local_path(data["source"])
        obj = cls(**data)
        obj.validate()
        return obj

    def validate(self):
        safe_endpoint(self.endpoint)
        safe_endpoint(self.schema_base_url)
        if any(self.stages.values()) or set(self.stages) != {"alignment", "segmentation", "annotation"}:
            raise ValueError("optional_stages_not_implemented")
        if self.root in {Path("/"), Path.home()}:
            raise ValueError("unsafe_output_root")
        if self.expected_sha256 and not re.fullmatch(r"[a-f0-9]{64}", self.expected_sha256):
            raise ValueError("invalid_expected_sha256")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", self.namespace):
            raise ValueError("invalid_namespace")
        if self.executor not in {"ray", "serial"} or not 1 <= self.concurrency <= 2:
            raise ValueError("invalid_executor_or_concurrency")
        if not 1 <= self.max_frames <= 300 or not 1 <= self.stride <= 1000:
            raise ValueError("invalid_frame_parameters")
        if not 32 <= self.grid <= 512 or not 1 <= self.span <= 200 or not 1 <= self.chunk_size <= 300:
            raise ValueError("invalid_geometry_parameters")
        if self.preview_fps != 10:
            raise ValueError("review_profile_requires_10fps")
        if self.source.is_relative_to(self.root) or self.root == self.source.parent:
            raise ValueError("source_and_output_must_be_separate")
        if not self.acquisition_complete:
            raise ValueError("acquisition_completion_must_be_confirmed")
        if self.delivery_base_uri is not None:
            from video2data.common.storage.objects import split_prefix
            split_prefix(self.delivery_base_uri)

    def delivery_uri(self, run_id):
        if not self.delivery_base_uri:
            raise ValueError("delivery_base_uri_not_configured")
        return self.delivery_base_uri + run_id + "/"

    def check_environment(self):
        self.validate()
        if not self.source.is_file() or self.source.is_symlink():
            raise ValueError("source_missing_or_symlink")
        if self.expected_mount:
            if not self.expected_mount_source:
                raise ValueError("expected_mount_source_required")
            for path in (self.root.parent, self.source):
                r = subprocess.run(["findmnt", "-n", "-o", "TARGET,SOURCE", "-T", str(path)],
                                   capture_output=True, text=True, check=True)
                parts = r.stdout.strip().split()
                if len(parts) != 2 or parts != [self.expected_mount, self.expected_mount_source]:
                    raise ValueError("storage_mount_mismatch")
        for binary in (self.ffmpeg, self.ffprobe):
            if shutil.which(binary) is None:
                raise ValueError("missing_media_binary")

    def parameters(self):
        keys = ("topic", "max_frames", "stride", "span", "grid", "chunk_size", "preview_fps")
        return {k: getattr(self, k) for k in keys}

    def snapshot(self):
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}

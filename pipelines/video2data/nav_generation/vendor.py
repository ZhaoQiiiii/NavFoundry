"""Load the original, checksum-pinned colleague archive without editing it."""
import os
from pathlib import Path
import sys
import zipfile

from video2data.common.storage.local import sha256

ORIGINAL_ARCHIVE_SHA = "28eacad088631e7ca1fea923f86f7d0590a3f067ef4343b3f35b25f932b4ae48"
ARCHIVE_SHA = "51ceb59b3667f4ffae63bda71bebf5809ea9cd3092d83bc77c52ed116ecbaf81"
ARCHIVE_NAME = "nav_t2v_source_20261022.zip"


def load_vendor(directory):
    archive = Path(__file__).with_name("vendor") / ARCHIVE_NAME
    if sha256(archive) != ARCHIVE_SHA:
        raise ValueError("colleague_archive_hash_mismatch")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            relative = Path(entry.filename)
            if relative.is_absolute() or ".." in relative.parts or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("unsafe_vendor_archive")
            if entry.is_dir() or "__pycache__" in relative.parts:
                continue
            target = directory / relative
            data = z.read(entry)
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError("vendored_source_modified")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    roots = list(directory.glob("**/nav_t2v/records.py"))
    if len(roots) != 1:
        raise ValueError("ambiguous_vendor_root")
    root = roots[0].parents[1]
    sys.path.insert(0, str(root))
    return root


def command_environment(root, app):
    env = os.environ.copy()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    env.update(PYTHONPATH=os.pathsep.join([str(root), str(app)]), PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", PYTHONUNBUFFERED="1")
    return env

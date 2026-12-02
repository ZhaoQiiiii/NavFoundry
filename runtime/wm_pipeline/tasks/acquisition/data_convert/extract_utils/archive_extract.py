"""Archive detection and extraction dispatcher."""

from pathlib import Path
import tarfile

from wm_pipeline.tasks.acquisition.data_convert.extract_utils import (
    safe_extract_tar,
    safe_extract_zip,
)


def is_archive(path: Path) -> bool:
    lower = path.name.lower()
    return path.suffix.lower() == ".zip" or lower.endswith(
        (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")
    )


def extract_archive(path: Path, dest: Path) -> bool:
    if path.suffix.lower() == ".zip":
        safe_extract_zip(path, dest)
        return True
    if tarfile.is_tarfile(path):
        safe_extract_tar(path, dest)
        return True
    return False

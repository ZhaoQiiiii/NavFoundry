"""Safe tar extraction helpers."""

from pathlib import Path
import tarfile

from wm_pipeline.tasks.acquisition.data_convert.extract_utils import is_relative_to


def safe_extract_tar(tar_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        for member in tf.getmembers():
            target = (dest / member.name).resolve()
            if not is_relative_to(target, dest):
                raise ValueError(f"unsafe tar member path: {member.name}")
        tf.extractall(dest)

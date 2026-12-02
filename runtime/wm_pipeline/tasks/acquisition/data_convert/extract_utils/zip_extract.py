"""Safe zip extraction helpers."""

from pathlib import Path
from zipfile import ZipFile


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def safe_extract_zip(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not is_relative_to(target, dest):
                raise ValueError(f"unsafe zip member path: {member.filename}")
        zf.extractall(dest)

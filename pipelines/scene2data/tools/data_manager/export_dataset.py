#!/usr/bin/env python3
"""Export a Scene2Data dataset in place as dataset.json + review.html."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_MANAGER = Path(__file__).resolve().parent
for path in (REPO_ROOT, DATA_MANAGER):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from preview_builder import (  # noqa: E402
    build_manifest,
    remove_legacy_preview,
    write_preview_file,
)
from shared.sequence_export import (  # noqa: E402
    REVIEW_PAGE_FILENAME,
    write_index_atomic,
)


def export_dataset(dataset_dir, *, source_dir=None, template_path=None,
                   title="Scene2Data Preview"):
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise ValueError("dataset_directory_missing: %s" % dataset_dir)
    index = build_manifest(dataset_dir, source_dir)
    index_path = write_index_atomic(dataset_dir, index)
    preview_path = write_preview_file(
        index, dataset_dir / REVIEW_PAGE_FILENAME,
        template_path=template_path, title=title, dataset_dir=dataset_dir)
    remove_legacy_preview(dataset_dir)
    return {
        "dataset_dir": str(dataset_dir),
        "index": str(index_path),
        "preview": str(preview_path),
        "counts": index["counts"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export dataset.json and review.html for a Scene2Data dataset.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--title", default="Scene2Data Preview")
    args = parser.parse_args(argv)
    try:
        result = export_dataset(
            args.dataset_dir,
            source_dir=args.source_dir,
            template_path=args.template,
            title=args.title,
        )
    except (ValueError, OSError) as exc:
        print("[Export] 错误: %s" % exc, file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

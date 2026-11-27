import json
import hashlib
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from wm_pipeline.tasks.acquisition.data_convert import Converter, write_jsonl


def converter_kwargs(
    *,
    input_roots,
    output_root,
    fps=5,
    min_sequence_images=4,
    extract_archives=True,
    copy_videos=False,
    path_style="absolute",
    data_source="unit_test",
    data_type="locomotion",
    gt_version="",
    method="image_sequence_to_video",
) -> dict:
    return dict(
        input_roots=input_roots,
        output_root=output_root,
        fps=fps,
        min_sequence_images=min_sequence_images,
        extract_archives=extract_archives,
        copy_videos=copy_videos,
        path_style=path_style,
        data_source=data_source,
        data_type=data_type,
        gt_version=gt_version,
        method=method,
    )


def test_image_sequence_converts_to_manifest_jsonl(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    frame_dir = raw_root / "dataset_a" / "nested" / "clip_0001"
    frame_dir.mkdir(parents=True)

    for idx in range(6):
        frame = np.full((32, 48, 3), idx * 20, dtype=np.uint8)
        assert cv2.imwrite(str(frame_dir / f"{idx:04d}.png"), frame)

    output_root = tmp_path / "converted"
    converter = Converter(
        **converter_kwargs(input_roots=[raw_root], output_root=output_root),
    )

    rows = converter.run()

    assert len(rows) == 1
    row = json.loads(rows[0].to_json())
    assert set(row) == {
        "video_id",
        "file_path",
        "video_path",
        "camera_pose_path",
        "type",
        "data_source",
        "data_type",
        "gt_version",
    }
    assert row["file_path"] == frame_dir.resolve().as_posix()
    assert row["type"] == "video"
    assert row["camera_pose_path"] == ""
    assert row["data_source"] == "unit_test"
    assert row["data_type"] == "locomotion"
    assert row["gt_version"] == ""

    video_path = Path(row["video_path"])
    assert video_path.is_file()
    assert row["video_id"] == hashlib.md5(video_path.read_bytes()).hexdigest()
    cap = cv2.VideoCapture(str(video_path))
    try:
        assert cap.isOpened()
        ok, frame = cap.read()
        assert ok
        assert frame is not None
        assert frame.shape[:2] == (32, 48)
    finally:
        cap.release()

    jsonl_path = output_root / "manifest.jsonl"
    write_jsonl(rows, jsonl_path)
    manifest_rows = [
        json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()
    ]
    assert manifest_rows == [row]


def test_image_sequence_from_archive_uses_source_archive_as_file_path(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    scene = "scene_0001"
    archive = raw_root / f"{scene}.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for idx in range(6):
            frame = np.full((32, 48, 3), idx * 20, dtype=np.uint8)
            ok, encoded = cv2.imencode(".png", frame)
            assert ok
            zf.writestr(f"{scene}/frames/{idx:04d}.png", encoded.tobytes())

    output_root = tmp_path / "converted"
    converter = Converter(
        **converter_kwargs(
            input_roots=[raw_root],
            output_root=output_root,
            method="archive_image_sequence_to_video_with_transforms",
        ),
    )

    rows = converter.run()

    assert len(rows) == 1
    row = json.loads(rows[0].to_json())
    assert row["file_path"] == archive.resolve().as_posix()
    assert not row["file_path"].startswith(str(output_root))


def test_unknown_conversion_method_fails(tmp_path: Path) -> None:
    converter = Converter(
        **converter_kwargs(
            input_roots=[tmp_path],
            output_root=tmp_path / "converted",
            method="missing_workflow",
        ),
    )

    with pytest.raises(ValueError, match="unknown conversion method"):
        converter.run()

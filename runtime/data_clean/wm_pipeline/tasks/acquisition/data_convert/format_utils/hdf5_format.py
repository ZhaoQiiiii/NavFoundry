"""HDF5 inspection and conversion helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Sequence, Tuple

from wm_pipeline.tasks.acquisition.data_convert.conversion import ManifestRow


class Hdf5FormatMixin:
    def collect_hdf5_rows(self, roots: Sequence[Path]) -> List[ManifestRow]:
        hdf5_files = [
            p
            for root in roots
            for p in self.walk_files(root)
            if p.suffix.lower() in {".h5", ".hdf5"}
        ]
        if not hdf5_files:
            return []
        try:
            import h5py  # type: ignore
        except Exception:
            self.warnings.append(
                "hdf5 files found but h5py is not installed; install h5py to extract image/video datasets"
            )
            return []

        rows: List[ManifestRow] = []
        for h5_path in hdf5_files:
            try:
                rows.extend(self.extract_hdf5_file(h5_path, h5py))
            except Exception as exc:
                self.warnings.append(f"failed to inspect hdf5 {h5_path}: {exc}")
        return rows

    def extract_hdf5_file(self, h5_path: Path, h5py_module) -> List[ManifestRow]:
        rows: List[ManifestRow] = []
        with h5py_module.File(h5_path, "r") as h5:
            datasets: List[Tuple[str, object]] = []

            def visitor(name: str, obj: object) -> None:
                if hasattr(obj, "shape"):
                    datasets.append((name, obj))

            h5.visititems(visitor)
            for name, ds in datasets:
                shape = tuple(int(x) for x in ds.shape)
                if len(shape) == 4 and shape[-1] in (1, 3, 4):
                    sample_name = self.slug_for(h5_path) + "__" + self.clean_name(name)
                    out = self.video_root / f"{sample_name}.mp4"
                    if not out.exists():
                        self.array_sequence_to_video(ds, out)
                    rows.append(
                        self.build_manifest_row(
                            file_path=f"{self.format_path(h5_path)}:{name}",
                            video_path=out,
                            camera_pose_path="",
                        )
                    )
        return rows


def list_hdf5_datasets(path: Path) -> List[Tuple[str, tuple[int, ...], str]]:
    import h5py

    datasets: List[Tuple[str, tuple[int, ...], str]] = []
    with h5py.File(path, "r") as h5:

        def visitor(name: str, obj: Any) -> None:
            if hasattr(obj, "shape"):
                datasets.append((name, tuple(int(x) for x in obj.shape), str(obj.dtype)))

        h5.visititems(visitor)
    return datasets

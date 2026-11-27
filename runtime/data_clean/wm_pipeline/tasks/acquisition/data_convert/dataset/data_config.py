from pathlib import Path


# Method is a reusable conversion workflow selector:
# - auto: extract archives, then run video / image sequence / hdf5 / mcap collectors.
# - image_sequence_to_video: convert image sequence directories to videos.
# - archive_image_sequence_to_video_with_transforms: extract archives, then convert image sequences with transforms.json poses.
# - video_with_csv_npz_pose: collect videos and attach CSV/NPZ pose sidecars.
# - mcap_stream_to_video_with_pose: extract video and pose streams from MCAP files.
# - video_with_hdf5_sidecar: collect videos and attach HDF5 pose sidecars.
#
# Run-time switches (edit before each run):
dataset_name = "dl3dv_test"
stage_output = True
tmp_root = "/ML-vePFS/infra_partner/tuna/datapipeline2_tmp"

DATA_TYPES = frozenset({"locomotion", "manipulation"})


def absolute_path(value) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"path must be absolute: {value}")
    return path.resolve().as_posix()


def dataset_config(
    *,
    dataset_name: str,
    input_root: str,
    output_root: str,
    jsonl_path: str,
    method: str,
    data_source: str,
    data_type: str,
    fps: float,
    min_sequence_images: int,
    path_style: str,
    extract_archives: bool,
    copy_videos: bool,
    gt_version: str,
) -> dict:
    if data_type not in DATA_TYPES:
        allowed = ", ".join(sorted(DATA_TYPES))
        raise ValueError(f"data_type must be one of: {allowed}")
    return dict(
        dataset_name=dataset_name,
        input_root=absolute_path(input_root),
        output_root=absolute_path(output_root),
        jsonl_path=absolute_path(jsonl_path),
        method=method,
        data_source=data_source,
        data_type=data_type,
        fps=fps,
        min_sequence_images=min_sequence_images,
        path_style=path_style,
        extract_archives=extract_archives,
        copy_videos=copy_videos,
        gt_version=gt_version,
    )


data_config = dict(
    omniworld=dataset_config(
        dataset_name="omniworld",
        input_root="/ML-vePFS/infra_partner/tuna/first_step/data/locomotion/Omniworld-game",
        output_root="/ML-vePFS/infra_partner/tuna/new/outputs/acquisition/omniworld",
        jsonl_path="/ML-vePFS/infra_partner/tuna/new/outputs/acquisition/omniworld/omniworld.jsonl",
        method="image_sequence_to_video",
        data_source="omniworld",
        data_type="locomotion",
        fps=30,
        min_sequence_images=8,
        path_style="absolute",
        extract_archives=True,
        copy_videos=False,
        gt_version="",
    ),
    dl3dv=dataset_config(
        dataset_name="dl3dv",
        input_root="/manifold-obs/world_model_data/open_source/DL3DV/raw_download/DL3DV-ALL-960P",
        output_root="/manifold-obs/world_model_data/open_source/DL3DV/dev2_0",
        jsonl_path="/manifold-obs/world_model_data/open_source/DL3DV/dev2_0/dl3dv.jsonl",
        method="archive_image_sequence_to_video_with_transforms",
        data_source="dl3dv",
        data_type="locomotion",
        fps=30,
        min_sequence_images=8,
        path_style="absolute",
        extract_archives=True,
        copy_videos=False,
        gt_version="",
    ),
    dl3dv_test=dataset_config(
        dataset_name="dl3dv_test",
        input_root="/manifold-obs/world_model_data/open_source/DL3DV/test_input_5",
        output_root="/manifold-obs/world_model_data/open_source/DL3DV/dev2_0_test_5",
        jsonl_path="/manifold-obs/world_model_data/open_source/DL3DV/dev2_0_test_5/dl3dv_test.jsonl",
        method="archive_image_sequence_to_video_with_transforms",
        data_source="dl3dv_test",
        data_type="locomotion",
        fps=30,
        min_sequence_images=8,
        path_style="absolute",
        extract_archives=True,
        copy_videos=False,
        gt_version="",
    ),
    sekai=dataset_config(
        dataset_name="sekai",
        input_root="/ML-vePFS/infra_partner/tuna/first_step/data/locomotion/sekai",
        output_root="/ML-vePFS/infra_partner/tuna/new/outputs/acquisition/sekai",
        jsonl_path="/ML-vePFS/infra_partner/tuna/new/outputs/acquisition/sekai/sekai.jsonl",
        method="video_with_csv_npz_pose",
        data_source="sekai",
        data_type="locomotion",
        fps=30,
        min_sequence_images=8,
        path_style="absolute",
        extract_archives=True,
        copy_videos=False,
        gt_version="",
    ),
    nuv=dataset_config(
        dataset_name="nuv",
        input_root="/ML-vePFS/infra_partner/tuna/first_step/data/manipulation/Nuv",
        output_root="/ML-vePFS/infra_partner/tuna/new/outputs/acquisition/nuv",
        jsonl_path="/ML-vePFS/infra_partner/tuna/new/outputs/acquisition/nuv/nuv.jsonl",
        method="mcap_stream_to_video_with_pose",
        data_source="nuv",
        data_type="manipulation",
        fps=30,
        min_sequence_images=8,
        path_style="absolute",
        extract_archives=True,
        copy_videos=False,
        gt_version="",
    ),
    xperience=dataset_config(
        dataset_name="xperience",
        input_root="/ML-vePFS/infra_partner/tuna/first_step/data/manipulation/Xperience-10M",
        output_root="/ML-vePFS/infra_partner/tuna/new/outputs/acquisition/xperience",
        jsonl_path="/ML-vePFS/infra_partner/tuna/new/outputs/acquisition/xperience/xperience.jsonl",
        method="video_with_hdf5_sidecar",
        data_source="xperience",
        data_type="manipulation",
        fps=30,
        min_sequence_images=8,
        path_style="absolute",
        extract_archives=True,
        copy_videos=False,
        gt_version="",
    ),
)

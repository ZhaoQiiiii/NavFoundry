"""camera_pose example for LONG videos (SLAM chunking enabled).

Differs from example/camera_pose.py only by the chunking block. Each chunk is
an INDEPENDENT SLAM whose poses are stitched into one global trajectory via
overlap-frame Umeyama alignment (see utils/pose_align). This bounds host RAM,
SLAM keyframe count, and VRAM to one chunk regardless of total video length.

TUNE chunk_size × workers_per_gpu empirically on the A800 with
tests/vipe/stress_test_vipe_memory.py (see its --chunk-sizes / --workers-per-gpu
sweep). The values below are a conservative starting point.
"""

workflow = dict(
    name="camera_pose_long_video_workflow",
    data=dict(
        input_path="/ML-vePFS/shared/world_model_data/benchmark/wm_pipeline/workflow_test_data/source.json",
        output_path="/ML-vePFS/infra_rd/neri/dataset/wm_data/wm_workflow/workflow_output",
    ),
    tasks=dict(
        camera_pose=dict(
            type="VipeTask",
            runtime=dict(num_workers=8, device="gpu", workers_per_gpu=1, overwrite=False),
            vipe_root="submodules/vipe",
            frame_start=0,
            frame_end=-1,
            frame_skip=1,                     # keep at 1 so txt row N == frame N == clip index space
            cached=False,
            pipeline="default",
            # ---- long-video SLAM chunking ----
            chunk_size=1620,                  # sampled frames per chunk (0 = off). 1620 = 20 clips of 81.
            overlap=81,                       # frames shared between adjacent chunks for alignment; multiple of clip_align
            clip_align=81,                    # MUST equal fixed_clip.clip_len so no clip straddles a chunk boundary
            vipe_overrides={
                # instance segmentation stays ON (vipe default). To speed up at
                # some pose-quality cost on dynamic scenes, uncomment:
                # "init.instance": None,
            },
        ),
    ),
)

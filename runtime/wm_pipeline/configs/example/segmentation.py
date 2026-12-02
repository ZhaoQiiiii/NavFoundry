workflow = dict(
    name="segmentation_workflow",
    data=dict(
        input_path="/ML-vePFS/infra_rd/chloe/dataset/wm_data/wm_workflow/wm_pipeline_debug.json",
        output_path="/ML-vePFS/infra_rd/neri/dataset/wm_data/wm_workflow/workflow_output",
    ),
    tasks=dict(
        fixed_clip=dict(
            # ---- operator binding (required): the BaseTask subclass name ----
            type="FixedClipTask",
            # ---- BaseTask runtime (required) ----
            runtime=dict(num_workers=10, device="cpu", workers_per_gpu=1, overwrite=False),
            # ---- slicing ----
            clip_len=40,  # frames per clip; trailing remainder is dropped
            # ---- frame extraction ----
            num_sample_frames=8,  # frames kept per clip: first + last + evenly-spaced middle
        ),
    ),
)

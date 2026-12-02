workflow = dict(
    # [required] workflow name (used for the per-run log file name).
    name="camera_pose_workflow",
    # [required] data block.
    data=dict(
        input_path="/ML-vePFS/shared/world_model_data/benchmark/wm_pipeline/workflow_test_data/source.json",
        output_path="/ML-vePFS/infra_rd/neri/dataset/wm_data/wm_workflow/workflow_output",
    ),
    tasks=dict(
        # the task key is the category slot; the operator is bound by `type` below.
        camera_pose=dict(
            # ---- operator binding (required): the BaseTask subclass name ----
            type="VipeTask",
            # ---- BaseTask runtime (required) ----
            runtime=dict(num_workers=8, device="gpu", workers_per_gpu=1, overwrite=False),
            # ---- vipe source location ----
            vipe_root="submodules/vipe",      # optional, default "submodules/vipe"
            # ---- stream params ----
            frame_start=0,                    # optional, default 0
            frame_end=-1,                     # optional, default -1 (to end of video)
            frame_skip=1,                     # keep at 1 so txt row N == frame N
            cached=False,                     # optional, default False
            # ---- vipe pipeline selection + Hydra dot-path overrides ----
            pipeline="default",               # optional, default "default"
            # Keys are Hydra dot-paths under vipe's `pipeline.*`; values below are
            # the defaults. Leave {} to use them all. `output.*` is managed by the
            # operator (in-memory run) and cannot be overridden here.
            vipe_overrides={
                # ---- init ----
                # "init.camera_type": "pinhole",       # pinhole | rad_tan | mei | ...
                # "init.intrinsics": "geocalib",       # geocalib | gt
                # "init.instance": None,               # instance-detection cfg, default off
                # ---- slam ----
                # "slam.keyframe_depth": "unidepth-l", # metric depth model
                # "slam.optimize_intrinsics": True,    # default: True unless init.intrinsics="gt"
                # "slam.buffer": 1024,
                # "slam.beta": 0.3,                    # translation/rotation flow weight
                # "slam.filter_thresh": 2.4,
                # "slam.warmup": 8,
                # "slam.keyframe_thresh": 4.0,
                # "slam.frontend_thresh": 16.0,
                # "slam.frontend_window": 25,
                # "slam.frontend_radius": 2,
                # "slam.frontend_nms": 1,
                # "slam.seq_init": True,
                # "slam.frontend_backend_iters": [16, 64, 256],
                # "slam.backend_thresh": 22.0,
                # "slam.backend_radius": 2,
                # "slam.backend_nms": 3,
                # "slam.backend_iters": 24,
                # "slam.init_disp": 1.0,
                # "slam.optimize_rig_rotation": False,
                # "slam.cross_view": True,
                # "slam.cross_view_idx": None,
                # "slam.adaptive_cross_view": False,
                # "slam.infill_chunk_size": 16,
                # "slam.infill_dense_disp": False,
                # "slam.map_filter_thresh": 0.05,
                # "slam.visualize": False,
                # "slam.ba.dense_disp_alpha": 0.001,
                # "slam.sparse_tracks.name": "dummy",
                # ---- post ----
                # "post.depth_align_model": None,
            },
        ),
    ),
)

"""wam_pipeline.common exposes one import surface mirroring root common."""

def test_import_surface():
    from wam_pipeline.common import (
        DataLoader, DataSaver, layout,
        get_logger, configure_worker_logging,
        set_log_dir, set_log_file_name, start_log_listener,
        worker_process, assign_gpu,
    )
    # data_io comes from wam (episode-keyed), not root
    assert hasattr(layout, "episode_key")
    assert DataLoader.__module__ == "wam_pipeline.common.data_io.data_loader"
    assert DataSaver.__module__ == "wam_pipeline.common.data_io.data_saver"
    # framework-agnostic tools are reused from root common
    assert worker_process.__module__ == "common.parallel.worker_utils"
    assert get_logger.__module__ == "common.logger"

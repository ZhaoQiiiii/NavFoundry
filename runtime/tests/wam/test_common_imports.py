"""wam_pipeline.common exposes one import surface mirroring root common."""

import common.logger as compatibility_logger
import common.utils.logger as canonical_logger
import wam_pipeline.common as wam_common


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
    # common.logger is a compatibility alias of common.utils.logger.
    assert get_logger is canonical_logger.get_logger
    assert get_logger is compatibility_logger.get_logger
    for name in ("configure_worker_logging", "set_log_dir",
                 "set_log_file_name", "start_log_listener"):
        assert getattr(wam_common, name) is getattr(canonical_logger, name)


def test_logger_compatibility_behavior():
    logger = wam_common.get_logger("test_common_imports")
    assert logger.name == "test_common_imports"
    assert logger.info("compatibility check") is None

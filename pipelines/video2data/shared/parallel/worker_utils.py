"""
worker_utils - multiprocess worker management utilities.

Provides:
    worker_process: entry point for each worker subprocess
    assign_gpu: GPU assignment via round-robin scheduling

Usage:
    from video2data.shared.parallel import worker_process, assign_gpu
"""

import os
from multiprocessing import Queue
from typing import List, Optional

from video2data.shared import configure_worker_logging, get_logger


def worker_process(
    task_class: type,
    task_init_kwargs: dict,
    items: List[dict],
    result_queue: Queue,
    gpu_id: Optional[int],
    log_queue: Queue,
    offset: int = 0,
    worker_id: int = 0,
) -> None:
    """Entry point for a worker subprocess.

    Sets ``CUDA_VISIBLE_DEVICES`` (if *gpu_id* is not ``None``) **before** any
    ``torch`` import occurs, then instantiates the task and processes the
    pre-sliced *items*.

    Results are sent as tuples via *result_queue*:

    * ``("success", idx)`` — item processed successfully
    * ``("skipped", idx)`` — item returned ``None``
    * ``("failed", idx)`` — item raised an exception
    * ``("done", worker_id)`` — sentinel signalling the worker is finished

    All log records emitted in the worker (including per-item errors) are
    forwarded through *log_queue* to the main process so they land in the single
    shared log file. See :func:`common.logger.configure_worker_logging`.

    Args:
        task_class: A :class:`BaseTask` subclass (not instantiated).
        task_init_kwargs: Keyword arguments to forward to ``task_class()``.
            Must contain at least ``input_path``, ``output_path``, ``device``,
            and ``num_workers``.
        items: The pre-sliced list of items for this worker to process.
        result_queue: A ``multiprocessing.Queue`` for sending per-item results
            and the final ``"done"`` sentinel.
        gpu_id: GPU index assigned by :func:`assign_gpu`, or ``None`` for CPU.
        log_queue: A ``multiprocessing.Queue`` for forwarding log records to the
            main process.
        offset: Global starting index for this worker's items.
        worker_id: Zero-based worker index, used in the ``"done"`` sentinel
            so the main process can identify which worker has finished.
    """
    # MUST set CUDA_VISIBLE_DEVICES at the VERY TOP, before ANY torch import
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Route all worker logs to the main process via the shared queue, so this
    # subprocess does not create its own log file.
    configure_worker_logging(log_queue)
    logger = get_logger("task.worker")

    task = task_class(**task_init_kwargs)

    try:
        for local_i, item in enumerate(items):
            idx = offset + local_i
            try:
                result = task.process_once(item)
            except Exception as e:
                logger.error("[item %d] %s", idx, e, exc_info=True)
                result_queue.put(("failed", idx))
            else:
                if result is None:
                    result_queue.put(("skipped", idx))
                else:
                    result_queue.put(("success", idx))
    finally:
        result_queue.put(("done", worker_id))


def assign_gpu(
    device: str, worker_id: int, num_gpus: Optional[int] = None
) -> Optional[int]:
    """Assign a GPU to a worker using round-robin scheduling.

    ``torch`` is imported **inside** this function to avoid fork-safety issues
    when called from a subprocess that hasn't yet spawned.

    Args:
        device: ``"cpu"`` or ``"gpu"``.
        worker_id: Zero-based worker index.
        num_gpus: Total number of available GPUs. When ``None``, auto-detected
            via :func:`torch.cuda.device_count`.

    Returns:
        GPU index (0-based) or ``None`` when ``device == "cpu"``.
    """
    if device == "cpu":
        return None
    if device == "gpu":
        import torch  # import inside function for fork-safety
        if num_gpus is None:
            num_gpus = torch.cuda.device_count()
        return worker_id % num_gpus
    return None

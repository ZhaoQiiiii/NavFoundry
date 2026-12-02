from abc import ABC, abstractmethod
from pathlib import Path
from queue import Empty
from typing import Any, Dict, List, Optional
import json
import logging
import math
import multiprocessing as mp
import time

from wam_pipeline.common import DataLoader
from wam_pipeline.common import DataSaver
from wam_pipeline.common import get_logger
from wam_pipeline.common import worker_process, assign_gpu
from wam_pipeline.common import start_log_listener
from wam_pipeline.common import layout


class BaseTask(ABC):
    def __init__(
        self, name: str = "task", config: Optional[Dict[str, Any]] = None, **kwargs: Any
    ) -> None:
        self.name: str = name
        self.config: Dict[str, Any] = config or {}
        _rt_keys = ("num_workers", "device", "workers_per_gpu", "overwrite")
        rt = self.config.get("runtime")
        if rt is not None:
            missing = [k for k in _rt_keys if k not in rt]
            if missing:
                raise ValueError(f"{name}: runtime config missing keys {missing}")
            self.params: Dict[str, Any] = {k: rt[k] for k in _rt_keys}
        elif all(k in self.config for k in _rt_keys):
            # Worker rebuild: parent flattened the validated runtime into kwargs.
            self.params = {k: self.config[k] for k in _rt_keys}
        else:
            raise ValueError(
                f"{name}: config requires a 'runtime' block with keys {list(_rt_keys)}")
        self.result: Dict[str, int] = {"total": 0, "success": 0, "failed": 0, "skipped": 0}
        # need subclasses to set these paths before running. input_path may be a
        # single path or a list of them (see the input_paths property).
        self.input_path: Any = Path(".")
        self.output_path: Path = Path(".")

        self.logger: logging.Logger = get_logger(f"task.{self.name}")
        self.build_task()
        self.saver = DataSaver(self.output_path)

    @abstractmethod
    def build_task(self) -> None:
        """build the task
        set input_path and output_path, transform config into params.
        Subclasses must implement this method.
        """
        ...

    @property
    def input_paths(self) -> list[Path]:
        """``input_path`` normalized to a list of source files.

        ``input_path`` may be a single path (str/Path) or a list/tuple of them;
        workflows can point at several jsonl/json inputs to be merged into one
        processing stream (see :class:`DataLoader`).
        """
        raw = self.input_path
        if isinstance(raw, (str, Path)):
            return [Path(raw)]
        return [Path(p) for p in raw]

    def run(self, *args: Any, **kwargs: Any) -> Dict[str, int]:
        start = time.monotonic()
        # ---- Phase 1: Pre-validation ----
        sources = self.input_paths
        if not sources:
            raise ValueError(f"{self.name}: no input path configured")
        missing = [str(p) for p in sources if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Input path(s) not found: {missing}")
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.result = {"total": 0, "success": 0, "failed": 0, "skipped": 0}

        # ---- Phase 2: Data Loading (merges all sources, dedups by episode_id) ----
        loader = DataLoader(
            sources,
            output_path=self.output_path,
            task_name=self.name,
            info_section=self.saver.info_section,
            overwrite=self.params.get("overwrite", False),
        )
        self.result["total"] = loader.total_count
        self.result["skipped"] += loader.skipped_count

        all_items = loader.fetch_all()
        if not all_items:
            # Nothing to process (empty source or every item gated out). Still
            # emit a run summary so the skip count is recorded.
            self._finish(start)
            return self.result

        # ---- Phase 3: Parallel Execution Setup ----
        try:
            mp.set_start_method("spawn")
        except RuntimeError:
            pass  # already set

        result_queue: mp.Queue = mp.Queue()
        log_queue: mp.Queue = mp.Queue()

        # Forward worker log records into the single shared log file.
        log_listener = start_log_listener(log_queue)

        num_workers: int = self.params.get("num_workers", 1)
        device: str = self.params.get("device", "cpu")

        task_init_kwargs: Dict[str, Any] = {
            "input_path": self.input_path,
            "output_path": self.output_path,
            **self.params,
        }

        # GPU assignment
        num_gpus = None
        if device == "gpu":
            import torch
            num_gpus = torch.cuda.device_count()
            num_workers = self.params.get("num_workers", 1)
            workers_per_gpu = self.params.get("workers_per_gpu", 1)
            num_workers = max(num_workers, num_gpus * workers_per_gpu)

        # Slice all_items into chunks for each worker
        chunk_size = math.ceil(len(all_items) / num_workers) if num_workers > 0 else len(all_items)
        chunks = [
            all_items[i : i + chunk_size]
            for i in range(0, len(all_items), chunk_size)
        ]

        completed_items: set[int] = set()
        done_workers: set[int] = set()
        restart_counts: dict[int, int] = {}
        MAX_RESTARTS = 5

        processes: list[mp.Process] = []
        for worker_id in range(num_workers):
            gpu_id = assign_gpu(device, worker_id, num_gpus)
            worker_items = chunks[worker_id] if worker_id < len(chunks) else []
            p = mp.Process(
                target=worker_process,
                args=(
                    type(self),
                    task_init_kwargs,
                    worker_items,
                    result_queue,
                    gpu_id,
                    log_queue,
                    worker_id * chunk_size,
                    worker_id,
                ),
            )
            p.start()
            processes.append(p)

        # ---- Phase 4: Result Collection ----
        # ``result_queue.get`` polls every 300s: alive workers (e.g. mid-way
        # through a long chunked-vipe video, which emits no per-item result for
        # a long time) are left running; only CRASHED workers (dead process
        # with items still unprocessed) are respawned with their remaining
        # items, up to MAX_RESTARTS times.
        while len(done_workers) < num_workers:
            try:
                status, idx = result_queue.get(timeout=300)
            except Empty:
                for worker_id, p in enumerate(processes):
                    if p.is_alive() or worker_id in done_workers:
                        continue
                    if restart_counts.get(worker_id, 0) >= MAX_RESTARTS:
                        self.logger.warning(
                            "worker %d exhausted %d retries — giving up, "
                            "%d items may be lost",
                            worker_id, MAX_RESTARTS,
                            sum(1 for j in range(len(chunks[worker_id]))
                                if (worker_id * chunk_size + j) not in completed_items),
                        )
                        done_workers.add(worker_id)
                        continue
                    # Items are processed in order, so completed ids form a
                    # contiguous prefix of this worker's chunk; the remaining
                    # suffix keeps the original global index = new_offset + i.
                    remaining = [
                        item for j, item in enumerate(chunks[worker_id])
                        if (worker_id * chunk_size + j) not in completed_items
                    ]
                    if not remaining:
                        done_workers.add(worker_id)
                        continue
                    new_offset = next(
                        j for j in range(len(chunks[worker_id]))
                        if (worker_id * chunk_size + j) not in completed_items
                    ) + worker_id * chunk_size
                    gpu_id = assign_gpu(device, worker_id, num_gpus)
                    if device == "gpu":
                        self.logger.info(
                            "restarting worker %d on GPU %s (%d items remaining, attempt %d/%d)",
                            worker_id, gpu_id, len(remaining),
                            restart_counts.get(worker_id, 0) + 1, MAX_RESTARTS,
                        )
                    else:
                        self.logger.info(
                            "restarting worker %d (%d items remaining, attempt %d/%d)",
                            worker_id, len(remaining),
                            restart_counts.get(worker_id, 0) + 1, MAX_RESTARTS,
                        )
                    restart_counts[worker_id] = restart_counts.get(worker_id, 0) + 1
                    p = mp.Process(
                        target=worker_process,
                        args=(
                            type(self),
                            task_init_kwargs,
                            remaining,
                            result_queue,
                            gpu_id,
                            log_queue,
                            new_offset,
                            worker_id,
                        ),
                    )
                    p.start()
                    processes[worker_id] = p
                if not any(p.is_alive() for p in processes):
                    break
                continue

            if status == "done":
                done_workers.add(idx)
            elif status == "success":
                completed_items.add(idx)
                self.result["success"] += 1
            elif status == "failed":
                completed_items.add(idx)
                self.result["failed"] += 1
            elif status == "skipped":
                completed_items.add(idx)
                self.result["skipped"] += 1

        # ---- Phase 5: Join Workers ----
        for p in processes:
            p.join()

        # Stop the log listener now that all workers have finished emitting.
        # Worker log records (including per-item errors) were forwarded through
        # log_queue and written to the single shared log file by the listener.
        log_listener.stop()

        # ---- Phase 6: Logging ----
        self._finish(start)
        return self.result

    @abstractmethod
    def process_once(self, item: dict) -> Any:
        """process one item, return the result. Subclasses must implement this method."""
        ...

    def _finish(self, start: float) -> None:
        """Record run duration: persist it in the summary and log completion.

        Keeps ``self.result`` counts-only; the elapsed time lives in the
        persisted summary and the ``log_done`` message (which fans out to both
        the console and the shared log file).
        """
        elapsed = round(time.monotonic() - start, 3)
        summary = {**self.result, "elapsed_seconds": elapsed,
                   "task_type": type(self).__name__}
        self.save_results(summary)
        self.logger.log_done(
            "Task %s completed in %.3fs: %s", self.name, elapsed, self.result
        )

    def save_results(self, summary: Dict[str, Any]) -> None:
        """Write the run summary to ``output_dir/log/summary/<name>_summary.json``."""
        summary_dir = layout.summary_dir(self.output_path)
        summary_dir.mkdir(parents=True, exist_ok=True)
        summary_path = summary_dir / f"{self.name}_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    def info(self) -> str:
        """output the task logs"""
        return f"Task: {self.name}"

    def prior_task_info(self, item: dict) -> Dict[str, Any]:
        """This task's own info section from ``log/info/<key>.json``.

        Returns ``data[info_section][self.name]`` (or ``data[self.name]`` when
        the saver has no section), ``{}`` when absent or unreadable.
        """
        key = layout.episode_key(item)
        path = layout.info_dir(self.output_path) / f"{key}.json"
        if not path.exists():
            return {}
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
        if not isinstance(data, dict):
            return {}
        section_key = getattr(self.saver, "info_section", None)
        if section_key is not None:
            section = data.get(section_key, {})
            rec = section.get(self.name) if isinstance(section, dict) else None
        else:
            rec = data.get(self.name)
        return rec if isinstance(rec, dict) else {}

    def plan_segments(self, item: dict) -> List[Dict[str, Any]]:
        """Per-segment action plan (see spec §6.2 precedence).

        Combines this task's prior per-segment records with the top-level
        ``item['segments']`` (which carry upstream validity). Each entry is
        ``{"segment": <seg>, "action": "rerun"|"reuse"|"skip"|"first"}``.

        Under ``overwrite`` prior per-segment records are ignored (full
        recompute), so every non-upstream-invalid segment becomes ``"first"``;
        upstream-invalid segments are still skipped.
        """
        overwrite = bool(self.params.get("overwrite", False))
        prior = [] if overwrite else self.prior_task_info(item).get("segments", [])
        prior_by_id: Dict[Any, Dict[str, Any]] = {
            r.get("segment_id"): r for r in prior if isinstance(r, dict)}
        plan: List[Dict[str, Any]] = []
        for seg in item.get("segments", []):
            rec = prior_by_id.get(seg.get("segment_id"))
            if rec is not None:
                action = "rerun" if rec.get("is_valid") is False else "reuse"
            elif seg.get("is_valid") is False:
                action = "skip"
            else:
                action = "first"
            plan.append({"segment": seg, "action": action})
        return plan

    def reuse_prior_segment(self, item: dict, section_key: str,
                            segment_id: str) -> Dict[str, Any]:
        """Prior caption row for ``segment_id`` from the enriched delivery block.

        Reads ``item[section_key]['segments']`` (merged in by the loader from
        the prior delivery file). Returns ``{}`` when not found.
        """
        block = item.get(section_key)
        if not isinstance(block, dict):
            return {}
        for row in block.get("segments", []):
            if isinstance(row, dict) and row.get("segment_id") == segment_id:
                return row
        return {}

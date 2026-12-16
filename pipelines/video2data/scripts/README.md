# Scripts

薄启动脚本与运维资产。所有 Python 入口在仓库根目录执行，使用 `PIPELINE_PYTHON` 指定的解释器。

| 目录 | 用途 |
| --- | --- |
| `pipeline/` | 主链入口：`run_stage.sh`、`run_video_dataset.py`、`prepare_video.py`、`prepare_samples.sh`、`export_managed_dataset.py`、`import_video_report.sh` |
| `review/` | 只读复核页面：`serve_results.sh`（单批次）、`serve_dataset.py`（已发布 dataset） |
| `validation/` | `manual_stage_smoke.py`、`benchmark_video_motion.py` |
| `reports/` | `export_timing.py` |
| `feedback/` | `build_feedback_review.sh`、`build_feedback_book.sh`、`build_feedback_scope.sh`、`compare_human_feedback.sh` |
| `maintenance/` | `export_private_repository.py` |
| `deploy/` | `drone-lineage-review.service`、`compose.yaml`、`nginx.conf`、Marquez 检查资产 |

```bash
PYTHONPATH=pipelines:. bash pipelines/video2data/scripts/pipeline/run_stage.sh --help
PYTHONPATH=pipelines:. bash pipelines/video2data/scripts/review/serve_results.sh --help
```

`PIPELINE_PYTHON` 未设置时使用 `python3`；生产部署显式指向项目虚拟环境。

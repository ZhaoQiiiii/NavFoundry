# Scripts 入口分类

按用途分类的启动脚本。`video2data/` 存放视频清洗与生成流水线的入口，`video2data/common.sh` 为这些 Shell 入口初始化源码路径：从任意目录运行都会定位仓库根目录，并把 `runtime/` 和仓库根加入 `PYTHONPATH`；调用方已有的 `PYTHONPATH` 保持优先。需要导入仓库模块的 Python 入口用 `__file__` 定位 `runtime/`，不依赖当前目录。

`PIPELINE_PYTHON` 指定实际执行的解释器；脚本本身不保存环境、凭据或数据路径。

| 目录 | 用途 |
| --- | --- |
| `video2data/pipeline/` | 视频主线：单步、批次、取样和报告导入 |
| `video2data/generation/` | 生成视频、素材变化和换景 |
| `video2data/screening/` | 生成视频筛查实验和人标对照 |
| `video2data/feedback/` | 反馈报告、回归和复判 |
| `video2data/review/` | 只读复核页面 |
| `video2data/reports/` | 只读统计与导出 |
| `video2data/maintenance/` | 私有仓库导出和打包 |
| `video2data/validation/` | CPU 单步冒烟验证 |
| `scene2data/` | 场景数据采集模块入口（独立环境，见 [`runtime/scene2data/README.md`](../runtime/scene2data/README.md)） |
| `backup/` | 原 ZeroFoundry 采集脚本备份，保持原样 |

`scene2data/` 是独立的场景数据采集模块，公开入口为 `scene2data/run_collect.sh`（采集/管理）、`scene2data/run_build.sh`（编译 SUPER）和 `scene2data/run_setup.sh`（构建镜像），所需配置与子脚本位于 `runtime/scene2data/`。它使用自己的 `runtime/scene2data/.venv`、`zero-foundry:scene2data` 镜像和配置目录，不依赖 `scripts/video2data/common.sh` 或视频清洗环境；部署、数据和测试说明见 [`runtime/scene2data/README.md`](../runtime/scene2data/README.md)。

## 入口

以下视频流水线入口均位于 `video2data/` 下。

### pipeline

| 入口 | 做什么 |
| --- | --- |
| `run_stage.sh` | 单步入口：`init` / `step` / `stages` / `result` |
| `run_batch.sh` | 批次入口：`prepare` 冻结计划，`run` 依次执行；恢复沿用 Run ID |
| `prepare_samples.sh` | 按计划有界取样，保存来源和哈希，不触发标注 |
| `run_full_replay.sh` | 从原片执行全链路及五路检查 |
| `import_video_report.sh` | 接入已有生成视频报告，输出清单交给 `run_batch.sh` |
| `prepare_video.py` | 仅视频输入：校验 MP4，生成 run/step 使用的 runtime 配置；`--template` 可读统一 YAML 或旧 JSON 模板，`--source-kind` 未给出时使用 `sources.video.source_kind` |
| `build_wam_dataset.py` | 复核包派生：build 候选 / annotate 指令 / export 训练发布 |
| `run_video_dataset.py` | 端到端入口：旧候选包流程，或 managed 训练/报告/复核包；managed 推荐 `--config`（支持 `extends:` 链）+ 可重复 `--config-overlay`，按顺序 merge 后写入 `<work_root>/run_config.resolved.json` |
| `export_managed_dataset.py` | managed 包的纯导出 / verify，不重跑模型；导出可用 `--run-config` + 可重复 `--config-overlay`（省略 `--output-root` 时使用配置中的 `output_root`） |
| `export_dataset_bundle.py` | 已有冻结结果的候选包 export / verify，不重跑模型 |

managed 批次的目录、训练读取、报告、复核服务和退出码见
[`runtime/video2data/handbook/DATASET_FILE_MANAGEMENT.md`](../runtime/video2data/handbook/DATASET_FILE_MANAGEMENT.md)。

用户配置入口是 `configs/base.yaml`；参照 `configs/example.yaml` 派生自己的覆盖 YAML（`extends: base.yaml`），只写需要覆盖的字段。字典深合并，列表整体替换，相对路径按声明它的 YAML 所在目录解析。

managed YAML 的 ViPE GPU 配置：`models.vipe.gpus` 只接受显式物理 GPU 列表（如 `[0, 1]`），不支持 `"auto"`；旧 `vipe.gpu: N` 仍可用，两者都未设置时默认 `[0]`。`models.vipe.min_free_memory_mb` 指定每个 worker 需要的最小空闲显存（MiB，默认 4096，显式 `0` 关闭检查）；启动任何 ViPE 窗口前会通过 `nvidia-smi` 检查每个指定 GPU，要求 `free_mb >= min_free_memory_mb * workers_per_gpu`，GPU 不可见、不存在、显存不足或检测失败会分别以 `gpu_not_visible`、`gpu_not_found`、`insufficient_gpu_memory`、`gpu_detection_failed` 快速失败。站点示例（2a100，2×A100-PCIE-40GB）使用 `gpus: [0, 1]` 和 `min_free_memory_mb: 20480`。

### generation

| 入口 | 做什么 |
| --- | --- |
| `prepare_asset_variations.py` | 由普通美术素材和变化配置准备计划；`--preset` 选择 `asset` / `civilian_flight` |
| `run_asset_variations.sh` | 美术素材变化的执行、恢复、质检和发布；透传 `--preset` |
| `prepare_game_art.py` | 准备独立游戏美术批次，只写计划；`--config` 可指定统一 YAML |
| `prepare_local_reference_pilot.py` | 准备本地参考片的画面质量试跑 |
| `run_background_studio.sh` | 视频换景操作页启动入口 |
| `run_r2v_quality.sh` | 生成视频质量动作入口：`prepare` / `run` / `status` / `verify` 等 |

### screening

| 入口 | 做什么 |
| --- | --- |
| `run_local_screening.sh` | 本地开发集筛查 |
| `local_screening_controller.py` | 有限重试的开发集控制器 |
| `model_experiment_controller.py` | 独立模型实验，只重试失败项 |
| `run_visual_criteria.sh` | 视觉标准批量筛查 |
| `run_caption_comparison.sh` | Caption 对照实验 |
| `run_physical_screening.sh` | 已发布视频补做生成画面筛选 |
| `run_prompt_video_screening.sh` | 已冻结 Prompt 筛查 |
| `run_badcase_specialists.sh` | 五路专项检查；`--preset v1/v2/v4` 选择检查配置 |
| `prepare_pi3_demo.py` | 从已有视频运行冻结 Pi3 Demo 验证配置 |

### feedback

| 入口 | 做什么 |
| --- | --- |
| `run_feedback_screening.sh` | 反馈标准影响检查；默认选择 `tasks.feedback_criteria` |
| `run_feedback_regression.sh` | 18 条回归和 2 条诊断 |
| `feedback_batch_controller.py` | 独立批次后台执行与页面刷新 |
| `build_feedback_book.sh` | 多页反馈报告整理 |
| `build_feedback_review.sh` | 反馈复核页 |
| `build_feedback_scope.sh` | 排除三类后的同样本对照 |
| `compare_human_feedback.sh` | 历史人标对照 |
| `reparse_feedback.sh` | 只读解析修复入口 |

### review

| 入口 | 做什么 |
| --- | --- |
| `serve_results.sh` | 单次运行复核页面 |
| `serve_collection.sh` | 多数据集只读复核页面 |
| `serve_dataset.py` | managed 包复核页面：training / reports / review |

### reports

| 入口 | 做什么 |
| --- | --- |
| `summarize_batch.sh` | 从发布清单和验收记录做批次只读汇总 |
| `summarize_visual_audit.py` | 已冻结生成画面检查的只读汇总 |
| `report_badcase_specialists.py` | 五路实验的只读汇总 |
| `evaluate_screening_versions.sh` | 筛查版本对照，不发模型请求 |
| `export_timing.py` | 运行耗时导出 JSON 和 CSV |

### maintenance

| 入口 | 做什么 |
| --- | --- |
| `export_private_repository.py` | 只导出当前源码，不含历史对象和运行数据 |
| `package_vendor.py` | 生成确定性的源码交接包 |

### validation

| 入口 | 做什么 |
| --- | --- |
| `manual_stage_smoke.py` | SpatialVID 单样本 CPU 六阶段冒烟，不调用标注模型 |

### backup

原 ZeroFoundry 采集流程的脚本备份，内容保持原样，不参与当前入口路径。

## 新增脚本

先判断属于哪个用途，放入 `video2data/<用途>/`；Shell 入口统一 `source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"`，Python 入口用 `Path(__file__).resolve().parents[3] / "runtime"` 加入 `sys.path`；需要导入根目录 `scripts` 包时再加入仓库根目录。同步更新相关文档和 `runtime/video2data/tests/test_script_entrypoints.py` 的入口清单。

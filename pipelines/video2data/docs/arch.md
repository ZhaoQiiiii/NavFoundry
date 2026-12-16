# video2data 架构

## 主链

```text
视频输入 → register → quality → analysis → vipe → export → sequence 数据集
                              verify（终态独立验收）
```

managed 主链固定执行 `register`、`quality`、`analysis`、`vipe` 4 个核心阶段；`export` 是终态操作，不是阶段；`verify` 只回读 Run 产物、模型证据和血缘，不重新计算。完整流程见 [pipeline.md](../../../docs/pipeline.md)。

## 阶段

| 阶段 | 键 | 代码位置 | 做什么 | 输出 |
| --- | --- | --- | --- | --- |
| 登记 | `register` | `core/stages/register/` | 校验视频/sidecar SHA-256，登记来源 | 输入行、来源记录 |
| 画质 | `quality` | `core/stages/quality/` | 解码，检查帧数/PTS、模糊、亮暗、冻结、闪烁 | 逐帧指标、异常区间 |
| 分析范围 | `analysis` | `core/stages/analysis/` | 按镜头变化和时间边界划分窗口，不导出切片 | 分析窗口、边界证据 |
| 轨迹估计 | `vipe` | `core/stages/vipe/` | 固定调用 ViPE，估计相机位姿、深度、内参 | 位姿、深度、内参产物 |
| 导出 | `export` | `core/export/` | 将通过验证的连续窗口写成 sequence 包 | `dataset_<id>/` |
| 独立验收 | `verify` | `core/verify/` | 回读当前 Run 或数据包、模型证据和血缘 | 验收结果、失败原因 |

`core/stages/registry.py` 保存阶段到实现函数的字符串地址；`core/orch/workflow.py` 按注册表执行并记录状态、checkpoint、耗时和血缘。

## 编排与入口

```text
scripts/run.sh
  → core/orch/run_video_dataset.py
  → prepare_managed_dataset()
      → validate_managed_preflight
      → Workflow.execute()
      → managed_run_snapshot()
      → export_sequence_dataset()
      → finalize_sequence()
```

- `python -m video2data.core`：主链运行、单步、验收、血缘查询。
- `python -m video2data.core.profiles`：配置驱动的统一入口、计划与 runtime 冻结；当前只注册 `video_to_review`。
- `core/orch/manual.py`：单步入口，只校验依赖并执行指定阶段；缺少上游直接报错。
- `core/orch/workflow.py`：四阶段执行、恢复、checkpoint、耗时与血缘。
- `core/orch/dataset_bundle.py`：managed preflight 与端到端调度。

## 输出数据包

一个批次输出为来源级序列数据集包 `dataset_<id>/`：

```text
dataset_<id>/
├── index.html                 唯一自包含离线复核页面
├── manifest.json
├── dataset.json               根相对的来源/序列索引
├── lineage.json               机器可读离线血缘
├── reports/
│   ├── summary.json
│   └── duplicates.json
└── video_<source_sha256>/
    ├── source.json
    ├── reports/
    │   ├── summary.json
    │   ├── stages/{register,quality,analysis,vipe,geometry,sampling}.json
    │   └── evidence/<range_id>/<file>
    └── sequence_<id>/
        ├── depth.npy
        ├── trajectory.npz
        ├── timestamps.npy
        ├── meta.json
        ├── record.json
        └── rgb.npy          可选（record_color=true）
```

身份与合同：

- video id：原始视频完整 SHA-256；相同内容复用同一组数组，路径别名记入 sources。
- sequence id：由源 SHA-256、源帧范围、analysis window、坐标域和导出规则决定；路径变化不重算。
- dataset id：由批次身份、导出规则和策略决定；`export_color` 开关参与 dataset 身份，不改变 sequence 身份。
- split 按源视频/已知重复组分配；同一源视频的序列不跨 `train`、`validation`、`test`。
- 缺失源帧、时间断点、模型失败或非有限位姿会拆开 sequence；不同窗口/坐标域不合并。

| 文件 | 合同 |
| --- | --- |
| `depth.npy` | float32 `[T,H,W]` 米；无效像素 NaN；不 resize、不截断 20 米 |
| `trajectory.npz` | float64 `p [T,3]`、`q [T,4]`（wxyz，reference←subject）；int64 `source_frame_indices`；可选 `intrinsics [T,3,3]` |
| `timestamps.npy` | float64 `[T]`，原始源 PTS，不重采样 |
| `meta.json` | 深度单位/无效值、时间采样、fps、坐标域、尺度与相机来源 |
| `record.json` | `schema=zero-foundry/sequence`、`status=ok`、身份字段及文件大小/SHA-256 |
| `rgb.npy` | 仅 `record_color=true`；uint8 `[T,H,W,3]`，需已验证的 `image_geometry` receipt |

根清单的 `artifact_complete`、`processing_complete`、`sequence_available` 是独立状态，不能互相替代；`training_eligible` 始终为 `false`。

## 血缘

- 运行期事件由 `Workflow.emit()` 写入 `runs/<run_id>/outbox/`，并尝试投递到 `common.run.lineage_endpoint`（默认 `http://127.0.0.1:15000`）；失败保留 pending，可用 `replay-lineage` 补发，不重跑模型。
- 导出包血缘由 `core/shared/lineage/package.py` 的 `build_package_lineage()` 离线生成，来源是当前 Run 的 `identity.json`、`config.json`、`stage_history.json` 和 `sequence_exports/*.json`；写入 `lineage.json` 并嵌入 `index.html`。
- 包内血缘不写入外部 URL、Marquez 地址或导出机绝对路径；验收检查 `lineage.json` 在清单中、`dataset_id` 一致、图边端点存在且无外部引用。
- `lineage_naming: zh_v1` 可启用中文 Job/Dataset 命名；Marquez 0.50 的 namespace 仅接受 ASCII，非 ASCII 逻辑名在投递层稳定映射，原事件和 UUID 不改。
- 展示规范：批次、处理项、产物、样本使用固定中文名；样本取稳定源 ID 前缀，不随排序重编号；失败/未执行状态明确显示，不伪造成功。

## 配置与边界

- 环境初始化由 `scripts/setup.sh` → `core/profiles/setup_env.py` 完成：维护仓库根 `.venv` 与 `pipelines/video2data/.venvs/vipe` 独立环境，并预热权重生成 manifest。
- 配置模板在 `configs/base.yaml`、`configs/example.yaml`；读取、合并、校验实现在 `core/profiles/run_config.py`、`sections.py`，schema 在 `core/shared/schemas/run_config.schema.json`。
- `configs/base.yaml` 的 ViPE 环境、缓存与 manifest 路径默认指向 `.venvs/vipe/`，按配置声明层解析为绝对路径；数据读写路径仍由 CLI 或配置提供。
- 配置身份固定为 `profile: zero-foundry`；旧字段 `common.qwen`、`common.run.annotation_workers`、`phash_distance`、`tasks` 会被拒绝，导出格式只支持 `sequence`。
- 产物是 review 结果，不自动等于训练准入；估计轨迹不是真实飞控动作，无独立参考时不宣称绝对精度。
- GPU、模型或凭据不可用时明确报错或标记 `blocked`，不伪造成功；旧 schema 导出包不再兼容。
- 新增阶段实现放 `core/stages/<stage>/stage.py` 并在 `registry.py` 登记；新来源准备放 `core/stages/register/sources/`。

# video2data 分布式架构设计

本文只描述 `pipelines/video2data` 的分布式架构。输入是已经落盘的视频、sidecar 和输入清单；输入视频的生产不在本文范围。当前只有机器 A，先验证单机 Spark local 闭环；跨机调度和自动接管待实现、实测。

video2data 的主链是：输入冻结 → 分片质检 → 批次统计 → 每视频序列处理 → sequence 导出和索引。Spark 只承担可按视频并行的 CPU 清洗；ViPE 等模型阶段继续由独立 GPU worker 执行，不放进 Spark executor。

## 架构与职责

```mermaid
flowchart LR
    P[运行配置与视频清单] --> F[输入冻结 / register]
    F --> S[Spark Driver]
    S --> E1[Executor: quality]
    S --> E2[Executor: quality]
    E1 --> C[Driver: 单样本结果提交]
    E2 --> C
    C --> D[批次统计]
    D --> V[每视频序列处理]
    V --> X[sequence 导出与索引]
```

| 部分 | 职责与边界 |
| --- | --- |
| 编排入口 | 固定运行配置和输入清单，冻结批次身份，分配分片并提交 Spark 作业；首版由 A 完成编排。 |
| Spark Driver | 按样本分片，校验每个样本只有一份有效结果，汇总 quality 和批次统计，写入阶段清单和血缘。 |
| Spark Executor | 执行可按视频独立运行的 CPU 阶段，首版只接 `quality`；复用 FFmpeg 和 OpenCV 算子。 |
| 序列 worker | 按视频执行 `analysis → vipe`；GPU 模型不进入 Spark executor。 |
| 产物存储 | 源视频只读；质检中间产物和最终 sequence 包分目录保存。多机阶段使用各节点以相同路径挂载的共享存储。 |
| 导出与索引 | 把通过的样本导出为 `dataset_<id>/video_<sha>/sequence_<id>/`，写质检报告、批次报告和数据集索引；不再使用旧 `publish` 阶段。 |

批次清单把“输入冻结”和“清洗/序列处理”连起来。调整质检阈值或重跑模型时，可以复用同一份输入清单，不重新登记源视频。

## 批次与输入契约

1. **冻结输入。** 清单至少记录 `sample_id`、视频绝对路径或 URI、SHA-256、sidecar、来源说明和配置身份。冻结后输入不可变；新增或替换视频使用新的批次 ID。
2. **冻结批次身份。** 批次记录 `batch_id`、配置 SHA、代码 SHA、导出规则版本、预期样本数和分片数。现有入口 `batch.py prepare` 只冻结配置、输入和 Run ID，`run` 才执行计算。
3. **分片提交。** 按视频分片，一个分片只处理清单内的样本；任务传递样本引用，不传递视频字节。首版沿用现有单批最多 64 个样本的限制，扩容在 Spark 结果一致性验证后单独处理。
4. **提交结果。** Executor 在尝试目录写中间产物；Driver 校验文件、行数、哈希和阶段回执，只提交每个样本的一份有效结果。
5. **关闭批次。** 所有预期样本都有终态后冻结批次结果：完整批次记录 `complete=true`；部分批次显式列出失败样本和缺失样本。已冻结批次不原地修改，补跑生成新版本。

## 阶段边界

| 阶段 | 执行位置 | 是否必需 | 说明 |
| --- | --- | --- | --- |
| `register` | Driver / 输入适配 | ✅ | 把输入清单转成来源记录，复核路径、SHA-256 和 sidecar；后续阶段只读冻结结果。 |
| `quality` | Spark Executor | ✅ | 解码、帧数、PTS、模糊、过暗、过曝、冻结、闪烁等；Spark 首版唯一并行的算子。 |
| `analysis` | 序列 worker | ✅ 必须 | 按镜头变化和时间边界划分析窗口；只输出范围，不调用模型。 |
| `vipe` | GPU worker | ✅ 必须 | 固定使用 ViPE 估计相机轨迹和深度；不进入 Spark executor。 |
| `export` | CPU worker / driver | ✅ 必须 | 组装、校验并原子发布 sequence 包。 |
| `duplicates` | 已删除 | ❌ | 不在 managed 主链；需要查重时由外部批次工具处理。 |
| `caption` | 已删除 | ❌ | 不再生成文字描述。 |
| `semantic_gate` | 已删除 | ❌ | 不再做语义一致性检查。 |
| `segments` | 已删除 | ❌ | 不再生成复核 MP4。 |
| `publish` | 不保留 | ❌ | 由 `export_sequence_dataset` 和数据集索引替代。 |

video2data 的默认产出是 sequence，因此 `register`、`quality`、`analysis`、`vipe` 和导出属于主链必跑。`duplicates`、`caption`、`semantic_gate`、`segments` 和 `publish` 都不在 managed 主链。

首版 Spark 只并行 `quality`。`analysis`、`vipe` 和 `export` 继续走现有按视频工作流；后续如需按分析窗口并行，应另设 GPU worker 池，不能把模型推理塞进 Spark executor。

## 清洗与结果提交

- **输入适配。** 将冻结清单转换为 `Workflow` 的来源记录，保留稳定 `sample_id`、路径和哈希。输入视频只读，登记结果和运行产物写入独立目录。
- **并行质检。** 在现有 `quality` 阶段增加 Spark 执行方式。Executor 按尝试隔离写质检产物；Driver 校验后提交每个样本的一份有效结果，再由工作流写阶段清单和血缘。
- **批次统计。** 汇总 quality 指标和样本状态，写批次报告；不在 managed 内做重复候选识别。需要查重时由外部批次工具处理。
- **序列生成。** 按视频执行 `analysis → vipe`，再调用 `export_sequence_dataset` 写 `depth.npy`、`trajectory.npz`、`timestamps.npy`、`meta.json` 和可选 `rgb.npy`。输出先写 staging，校验通过后整体改名，不覆盖已有有效包。
- **完成判定。** 只保留训练数据口径：

  ```text
  data_complete
    = register + quality + analysis + vipe + export
  ```

  人工复核读取报告和序列页，不生成额外阶段。

## 失败与重试

- Spark 任务失败只影响当前分片；重试写新的尝试目录，Driver 只提交通过校验的那一份结果。
- 批次冻结后输入不可变；同一份清单可以幂等重跑，结果按 `sample_id` 和内容哈希复用。
- 模型阶段失败时，样本记为 `failed` 或 `blocked`，不生成声明完整的 sequence 包；已生成的 staging 目录清理，不留下半成品。
- 多机阶段需要共享存储、原子领取和任务租约；现有本地文件锁和本地状态文件不能直接当作分布式锁使用。

## 分阶段验收

| 阶段 | 验收方法与通过条件 |
| --- | --- |
| A 上验证 Spark local | 使用同一批已有视频、同一版算子和阈值，对比现有串行入口与 `local[4]` 的样本处置、解码帧数和异常区间。记录端到端耗时与峰值内存。用 `local[4,2]` 验证一次可恢复的任务失败，确认每个样本只有一份已提交结果。 |
| A 上验证单机闭环 | 冻结一份输入清单，跑 `register → quality → analysis → vipe → export`。验证失败样本不进入完整批次、同一清单可重跑、结果能回查原始文件。 |
| A、B 验证跨机 Spark | 向 Spark Standalone 提交同一份批次清单。A 运行 Master，并以 `client` 模式提交作业，让 Driver 留在 A；A、B 都运行 Worker。确认两台机器实际执行质检任务、共享路径可读，并测量共享存储吞吐。 |
| A、B 验证模型边界 | 确认 ViPE 继续由独立 GPU worker 执行，不占用 Spark executor；质检扩缩容不影响模型服务，模型服务故障也不会被误判为 Spark 任务失败。 |

Spark local 运行在 A 上，适合验证流水线、结果一致性和单机并行收益。跨机调度、共享存储吞吐和节点接管在第二台机器可用后验收。Spark 运行环境放在独立清洗镜像中，避免与模型运行依赖耦合。[Spark 提交与 local 模式](https://spark.apache.org/docs/4.1.3/submitting-applications.html)

## 暂不实现

- 只并行 `quality`；`analysis` 和 `vipe` 的分布式执行不在首版范围。
- 不扩大到现有 64 样本上限之外，先验证结果一致性。
- 不实现跨机分布式锁、任务租约和自动接管；这些在第二台机器可用后单独设计。
- 不在本文范围：输入视频的生产、上游清单生成和其他 pipeline。

## 参考

- [视频清洗流程](pipeline.md)
- [阶段注册与执行顺序](../pipelines/video2data/tasks/registry.py)
- [工作流与 checkpoint](../pipelines/video2data/workflows/web_video_to_dataset/workflow.py)
- [批次入口](../pipelines/video2data/workflows/web_video_to_dataset/batch.py)
- [质检算子](../pipelines/video2data/tasks/processing/filter/media_quality_filter/__init__.py)
- [sequence 导出](../pipelines/video2data/tasks/conversion/dataset_export/sequence_bundle.py)

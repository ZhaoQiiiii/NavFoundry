# 中文执行视图与模型显示名

> 历史记录：本文描述旧九阶段发布包与旧页面（`/api/catalog`、`/overview`、`/timing`、`/intermediates`）；这些实现与页面已退出支持，以下内容仅用于追溯。

本次只调整展示，不重新执行算子，不更改冻结清单、Dataset ID、Run ID 或历史事件。模块仍在原架构的 `review/`；底层任务不迁移。

## 运行依据

`pipelines/video2data/core/web/backend/presentation.py` 从发布清单、样本实际结果、阶段合同和计时记录生成只读视图，由 `/api/catalog` 的 `presentation` 字段提供。

- `deepseek-v4.1-flash-1017-h20` 显示为 **DeepSeek1017 · 共享接口**。这是实际请求的服务标识，不代表本任务核验过后端权重或 GPU 配置。
- 真正使用 Qwen 的历史记录仍显示 Qwen。新运行阶段键为 `caption`；旧 `qwen` 仅用于历史展示，不再作为新阶段键。
- 每个阶段显示输入、实际工作、算法或模型、输出、执行状态、耗时口径以及原始 Run / Dataset 标识。
- 模型阶段使用样本结果判断执行状态，不用编排函数返回成功代替模型已调用。SpatialVID 已有来源轨迹时，ViPE 为“不适用 / 未调用”；0.293 秒只是本批适用性检查耗时。
- 有独立样本计时时显示“本样本”；重复检测、语义汇总、冻结等共享耗时显示“本批合计”。不平均分摊，不把子步骤再加到父阶段。
- 人工复核、模型判断、训练准入和执行成功相互独立；缺失记录不显示完成。

## 页面

`/` 是样本与证据页面，`/overview` 是总览，`/timing` 是逐层计时，`/lineage` 是中文执行血缘。

中文血缘从真实阶段合同中的输入输出标识生成。每一行可以展开查看原始 Dataset ID 和 Run ID；它不是新造的运行，也不是从示意图猜出来的连线。血缘验收状态来自保存的验收快照，不等同于实时服务健康检查。

## Marquez 展示适配

`pipelines/video2data/scripts/deploy/marquez-evidence-view.js` 是只读显示适配器，批次入口统一在
`pipelines/video2data/scripts/deploy/marquez-evidence-routes.json` 登记，当前包括 5 条和 30 条 SpatialVID。
只匹配已登记的命名空间，不猜测批次、不改数据库、不影响其他历史记录。
访问对应 Marquez 图时显示规范命名的证据页面；追加 `raw=1` 返回原始技术图。
所有名称统一使用 [固定命名规范](readable_lineage.md)，不在页面中另外起名。

本地演示依赖 SSH 转发：13000 为 Marquez Web，8131 为 5 条结果服务，8132 为
30 条结果服务。这是部署配置，不是通用公网地址。中文页只允许同源与本机
Marquez 页面嵌入，不能把管理接口开放公网。

部署时备份 Marquez 静态入口，将适配器和路由 JSON 放到 Web 静态目录，并追加
script 引用；更新显示逻辑时只重启对应结果服务。新批次接入时登记路由并验证
命名空间与真实结果一致，不另写一份页面。恢复原始入口并移除引用即可撤销，
数据与历史完全不变。未配置适配器时，直接用 `/lineage` 查看同一套中文证据。

## 回归检查

`video2data/tests/test_presentation.py` 覆盖共享模型名称、历史 Qwen 保留、未调用状态、缺失记录、部分失败，以及单样本计时不摊分和不重复累加。另结合已有计时、架构、共享接口、视频处理、SpatialVID 与血缘协议测试。

最新五条 SpatialVID 的实测详情见 [spatialvid_benchmark.md](spatialvid_benchmark.md)。历史批次不得用本次 DeepSeek 名称重新标注。

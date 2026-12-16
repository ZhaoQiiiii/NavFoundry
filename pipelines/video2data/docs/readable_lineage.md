# 中文血缘与数据包离线视图

历史批次映射、当前 Run 网页查看器及旧页面（`/overview`、`/intermediates`、`/results` 等）已退出支持；本页说明当前命名与导出包内离线血缘。

## 固定显示规范

历史事件只读显示与命名映射保留在 `shared/lineage/naming.py` 的 `DISPLAY_STAGES`、
`DISPLAY_ARTIFACTS` 和 `sample_label`；不按旧 stage 名称全量删除。

| 对象 | 固定格式 / 示例 | 单独展示，不拼进主名称 |
| --- | --- | --- |
| 批次 | SpatialVID · 清洗与复核 | 数量、日期、Run ID |
| 处理项 | 标注 · 内容描述与指令比对 | DeepSeek1017 / Qwen、算法、状态、耗时 |
| 产物 | 画质检查报告、内容标注结果、视频片段与来源映射、冻结复核包 | 完整 Dataset ID、哈希和版本 |
| 样本 | SpatialVID · 视频 a5303d8f | 完整源 ID、文件路径 |

样本统一取稳定源 ID 的前缀，不在不同页面交替用前八位/后八位，也不随批次
排序重编号。短前缀只用于导航，真实 URL 和回查仍使用完整 ID；碰撞时显示完整
ID 区分。未知样本不猜场景名称。

换模型、失败重试或状态变化，不改变处理项和产物的主名称。未执行仍在状态栏
明确标注。历史 Marquez 原生标识和不可变事件保持原样；中文汇总视图提供统一
显示名称，展开详情可查看实际标识。此调整不重新处理数据、不新增血缘事件。

## 血缘身份与兼容

配置 `lineage_naming: zh_v1` 为新运行启用中文 Job 和 Dataset 名称。
由 `shared/lineage/naming.py` 统一映射，真实发送到 Marquez；不是前端临时改字。
例如 `02-完整解码与画质检查__<完整内容摘要>`。前缀解释职责，后缀保留完整身份，
版本 Facet 仍保留 Manifest 哈希。复核包的 canonical `review_*` 版本不变。
指定 Run 的独立验收核对真实服务中的中文输入输出名。

Marquez 0.50 的 namespace 只接受 ASCII，Job/Dataset 名称支持中文。
非 ASCII 逻辑命名空间在投递层稳定映射，原始 pending/sent 事件不修改；
`outbox/transport/` 保存精确投递包、原/投递摘要和兼容原因。
UUID、事件时间、输入输出名称、Manifest 及算子文件均保持不变，补发不触发模型。

未配置时继续使用旧命名。历史发布物、事件、Job 和运行记录不改写。
新批次允许显式设置 `batch_limit`（1–64），默认仍为 16；超限拒绝，不隐式扩容。

导出时 `shared/lineage/package.py` 只读当前 Run 的 `identity.json`、`config.json`、
`stage_history.json` 与 `sequence_exports/*.json`，生成包根 `lineage.json`，并嵌入根
`index.html` 的执行血缘与 Marquez 风格离线关系图：包含 run_id、namespace/wire_namespace、
代码哈希、四阶段记录状态、输入/输出数据集和关系图。未执行/失败/缺失阶段明确显示，
不要求旧 `dataset_manifest.json`，不伪造连线，也不读取其他 Run 的 receipts。
包内不写入 `file://`、`http://127.0.0.1:13000` 或导出机绝对路径；独立验收会校验
`lineage.json` 在清单中、dataset_id 一致、图边端点存在且无外部引用。

当前 Run 网页查看器与 Marquez 页面适配器已删除；历史发布物、事件、Job 和运行记录保持只读，不原地改写。
阶段执行成功、验收结果、人工复核和训练准入是独立状态。

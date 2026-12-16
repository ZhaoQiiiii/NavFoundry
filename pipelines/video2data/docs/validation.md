# 本版运行和验收记录

当前主链固定为 `register → quality → analysis → vipe → export → verify`；旧九阶段执行/发布链、Qwen/Caption、切分、旧发布页面和旧命令（`trace`、`review`、`publish`）已退出支持。`docs/evidence/framework-validation.json` 与历史运行结果保留为冻结证据，不重写、不再按当前代码重跑。

## 当前验收方式

- 合同与回归：`PYTHONPATH=pipelines:. .venv/bin/python -m pytest pipelines/video2data/tests -q`。CPU 测试覆盖四阶段主链、sequence 导出/包回读验收、单文件 HTML 复核页、配置迁移、血缘协议和页面资源；模型调用由 fixture 隔离。
- 手动 CPU 冒烟：`scripts/validation/manual_stage_smoke.py` 使用真实 FFmpeg 视频，在新 root 中依次只执行 `register`、`quality`、`analysis`，检查非法 stage、缺失依赖、质量重用不重写、`next_stage=vipe` 且不调用模型。
- CLI 检查：`python -m video2data.core --help`、`python -m video2data.core.framework operators`、`run_video_dataset.py --help`、`export_managed_dataset.py --help`。
- 页面验收：当前 Run 页面 `/`、`/manual`、`/lineage` 只读；正式 sequence 包使用 `review_page_browser.cjs` 通过 `file://` 打开单文件 `index.html`，验收无外部请求、来源筛选、阶段报告、缩略图、轨迹和本地复核意见导出。Browser 运行需要 Playwright 与浏览器，条件不满足时记录未执行，不以 Node 语法检查冒充通过。
- GPU / Marquez：真实 ViPE 权重、GPU 闭环与 Marquez 服务需要实际部署环境；缺少条件时单独标注“未执行”，不与 CPU 验收结果混报。

## 历史记录

2026-10-22 / 2026-10-23 / 2026-10-26 的 Qwen、DeepSeek、Pi3X、切分与发布验证属于旧九阶段链路；相关结果、失败与修正记录保留在同目录历史文档与 `evidence/framework-validation.json` 中，供追溯使用。当前模型与页面字段以最终代码为准，旧样本的 `review_*` 发布物只读保留，不原地升级；旧 schema 导出包不再兼容，需要重新导出。

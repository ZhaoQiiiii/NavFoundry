# video2data 流程

```text
视频输入 → register → quality → analysis → vipe → export → sequence 数据集
```

managed 主链固定执行 4 个核心阶段；`export` 是终态操作，不是阶段。

| 阶段 | 键 | 代码位置 | 做什么 | 输出 |
| --- | --- | --- | --- | --- |
| 登记 | `register` | `core/stages/register/` | 校验视频和 sidecar 的 SHA-256，登记来源 | 输入行、来源记录 |
| 画质 | `quality` | `core/stages/quality/` | 解码、帧数/PTS，检查模糊、过暗、过曝、冻结、闪烁 | 逐帧指标、异常区间 |
| 分析范围 | `analysis` | `core/stages/analysis/` | 按镜头变化和时间边界划分窗口，不导出切片 | 分析窗口、边界证据 |
| 轨迹估计 | `vipe` | `core/stages/vipe/` | 用 ViPE 估计相机轨迹、深度和内参 | 位姿、深度、内参产物 |
| 导出 | `export` | `core/stages/export/` | 把通过验证的连续窗口写成 sequence 包 | `depth.npy` 等 sequence 文件 |
| 独立验收 | `verify` | `core/stages/verify/` | 回读产物、模型证据和血缘 | 验收结果、失败原因 |

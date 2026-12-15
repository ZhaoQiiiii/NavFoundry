# ZeroWAM 序列接入交接

状态：ZeroFoundry 本仓库的验收终点是公共 reader
`shared.sequence_data.load_sequence` / `read_depth_m`。ZeroWAM 的窗口、State–Goal、
坐标策略与动作标签**尚未在本仓库实现**；本文只固定交接语义与待决问题，不宣称
训练管线已经接通。

## 1. 可用的输入视图

```python
from shared.sequence_data import load_sequence, read_depth_m

sequence = load_sequence("/path/to/sequence")
sequence["schema"]          # zero-foundry/sample-v1 | zero-foundry/sequence-v1
sequence["sequence_id"]
sequence["timestamps"]      # float64 [T]，原始 PTS 秒
sequence["trajectory"]["p"] # [T,3]
sequence["trajectory"]["q"] # [T,4]，wxyz，reference←subject
sequence["trajectory"]["v"/"a"/"j"]  # 仅在数据实际提供时存在
sequence["trajectory"]["intrinsics"] # [T,3,3] 或 None
sequence["meta"]            # 统一语义视图
sequence["goal"]            # scene 任务目标；video 为 None
rows = read_depth_m(sequence, [0, 1, 2])  # float32 [B,H,W] 米，无效像素 NaN
```

两条来源共享字段名、时间单位、米制深度与 p/q 语义；差异保留在
`meta`、`goal` 和可选字段中，不补零、不伪造。

## 2. 已确认的语义

| 项目 | scene2data | 视频 sequence-v1 |
| --- | --- | --- |
| 深度 | uint16 毫米，0 无效，reader 转米 | float32 米，NaN 无效，不截断 |
| 时间 | 均匀网格或实测时间轴 | 原始源 PTS，不强制 30 Hz |
| p/q 主体 | body；world | camera；estimated_world |
| q | wxyz，reference←subject | 同左 |
| 尺度 | simulator_metric | predicted_metric（不是真值） |
| 导数 v/a/j | 仿真 odom + 差分 | 不生成；有值才声明来源 |
| 任务目标 | `goal.json` 为真实任务目标 | `goal_kind=unavailable`，无 goal |
| 内参 | 相机合同固定 K，reader 广播 | 只有 receipt 证实后才作为投影 K；否则 native/unverified |

`camera_proxy` 不会被提升为 body state；`predicted_metric` 不会被升级为 ground
truth。旧 phase1 训练包的 25 维数组已随旧导出格式一起停止提供；即使未来出现同形
数组，**同形也不代表语义相同**。

## 3. ZeroWAM 需要自行决定并实现的事项

以下事项明确不属于本仓库交付：

1. 九帧窗口（或其它窗口）的帧选择、时间容差与不足时的拒绝策略。
2. 深度几何：无效像素处理、裁剪、缩放、内参对齐与是否需要相机外参。
3. body/camera 坐标策略：模型输入使用 camera 还是 body；缺失机体外参时如何
   保持来源标记，而不是补单位外参。
4. goal 策略：视频没有真实任务目标；是否使用 hindsight terminal、如何避免把
   clip 尾帧写成任务目标。
5. 统计量：只用 `split=train` 计算归一化统计，验证/测试 split 不参与。
6. 动作标签资格：v/a/j 或动作拟合只在来源与尺度证据充分时生成；不要为零填充
   的动作提供训练资格。

## 4. 建议的接入与验收边界

- 以 `load_sequence` 等价视图为输入，不在 ZeroWAM 中重新解析落盘 JSON。
- 先用 CPU fixtures 验证窗口/深度/时间语义，再使用真实导出的 sequence 包。
- 真实验收至少包含：纯导出 → `verify` → 移动包 → reader/复核读取；旧预测缺少
  `image_geometry` receipt 时默认关闭 RGB，core depth/p/q 验收仍应完成。
- 训练前再检查根状态：`sequence_available=true` 与 `training_eligible=false`
  同时成立是正常的；后者表示 ZeroWAM 尚未完成训练准入，而不是数据损坏。

## 5. 本次仓库验收状态

- 导出端已收敛为来源级 sequence-v1：旧 phase1-v1 配置、writer/loader/verifier/
  schema 和 sample UI 已删除，请求旧格式会以 `unsupported_data_format` 或
  `unsupported_dataset_format` 明确拒绝；内部预测缓存
  `zerofoundry-phase1-prediction-v1` 保留，已有成功预测可纯导出而不重跑模型。
- 最终包为 `dataset_<id>/{index.html,manifest.json,dataset.json,assets,reports,video_<sha>}`；
  每个来源有 `source.json`、来源级 reports/review 和自己的
  `sequence_<id>/` 连续序列。旧 sequence-dataset-v1 仍可读/verify/review，
  历史包不原地搬迁；历史意见不自动复制。
- CPU fixture 覆盖：两来源同一 reader、米制深度一致、30 米不截断、原始 PTS
  保留、p/q 重建 c2w、缺帧/时间跳变/域切分不拼接、移动目录可读、哈希/行数/
  未知 schema/未完成 record 拒绝、新包复核与意见追加、来源 scope 隔离。
- 真实数据只读验收：本仓库工作区未找到带原预测产物的成功 ViPE run，因此
  “真实 run 纯导出 → verify → 移动 → reader/复核”未执行；未自动采集、未重新
  推理、未安装模型。已发布 scene 样本可由公共 reader 读取（167 帧、480×640）。
- ZeroWAM 训练侧：未修改、未验证、未宣称可用。

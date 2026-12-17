# Scene2Data 数据格式

Scene2Data 与 Video2Data 现在使用同一套 sequence 合同；公共 reader/loader 位于
`shared/sequence_data/`。Scene2Data 输出不再生成
独立 goal 文件；`schema` 统一为 `zero-foundry/sequence`。

## 1. 样本目录

正式布局是场景下的并列 flat 目录：

```text
<scene>/g<组号>_t<目标>/
├── depth.npy        # (N,H,W) float32，米；NaN 为无效值
├── trajectory.npz   # p/v/a/j/q，float64
├── timestamps.npy   # (N,) float64，秒，严格递增
├── meta.json        # 统一语义字段
├── record.json      # schema=zero-foundry/sequence，status=ok
└── rgb.npy          # 可选，uint8 [N,H,W,3]
```

旧 grouped 布局 `<scene>/<group>/<target>/` 仍可发现和读取；采集批次内部继续使用
grouped。`record.json.sequence_id` 在正式 flat 样本中与目录名一致。

## 2. 文件合同

- `depth.npy`：`(N,H,W)` `float32` 米；有效值有限且 `>0`，`NaN` 无效。采集输入仍可为
  uint16 毫米，写出时乘 `0.001`，原始 `0` 转为 `NaN`。
- `trajectory.npz`：`p/v/a/j` 为 `(N,3)` `float64`，`q` 为 `(N,4)` `float64` wxyz；
  写出前归一化到 sequence 局部世界系，首帧为 `p=[0,0,0]`、`q=[1,0,0,0]`。
- `timestamps.npy`：`float64` 秒；正常 finalize 重采样为 30Hz 均匀网格，失败时保留源
  时间轴并用 `meta.time_sampling` 标明。
- `meta.json`：统一字段包含 `depth_scale_m=1.0`、`depth_invalid_value="nan"`、
  `timestamps_unit="seconds"`、`time_sampling`、`fps`、`state_frame="world"`、
  `coordinate_domain`、`pose_subject="body"`、`subject_axes="unspecified"`、
  `reference_axes="unspecified"`、`orientation_order="wxyz"`、
  `orientation_semantics="reference_from_subject"`、`scale_status="simulator_metric"`、
  `ground_truth_fields=["depth","p","v","q"]`、`state_sources`、
  `world_from_sequence`（4x4，局部系到原始场景世界系）以及 `camera`
  （保留 `frame_id/K/D/R/P/pitch_deg/pitch_source`，`intrinsics_source="meta_camera"`，
  `body_extrinsics=null`）。
- `record.json`：`schema="zero-foundry/sequence"`、`status="ok"`、
  `producer="scene2data"`、`sequence_id`、`coordinate_domain`、`frames`、
  `record_color`（bool）、`files`（必需文件 + `rgb.npy` 的 `bytes`/`sha256`），并保留
  采集字段 `dataset/scene/group_id/target_index/target_type/config/renderer/simulator/
  exit_code` 等。`status=ok` 是样本已发布的唯一标记。

## 3. 采集字段说明

- `record.json` 由 `run_data_saver.sh` 在所有数据文件之后原子写入；
  `status=ok` 只有在目标到达、尾帧收尾完成、DataSaver 成功退出且统一合同校验通过时写入。
- 独立 goal 文件已删除，不再生成；续采排除位置从已发布样本 `trajectory.npz` 末帧经
  `meta.world_from_sequence` 变换回场景世界坐标得到。
- `record_color` 为 bool；启用时存在 `rgb.npy`。
- 预览页面 `index.html` 读取 `depth.npy` 为 `float32` 米（NaN/非正为无效），不请求
  独立 goal 文件，渲染轨迹前使用 `meta.world_from_sequence` 还原到场景世界坐标以对齐
  `3dgs.ply`。

## 4. 读取

训练或跨来源工具直接使用公共 loader：

```python
from shared.sequence_data import load_sequence_dataset

dataset = load_sequence_dataset("/path/to/scene2data/dataset")
item = dataset[0]
```

`scene2data` 自身运行环境不 import `video2data`；格式一致性通过同一落盘合同与测试验证。

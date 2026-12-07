# WAM Phase 1 / Phase 2 训练数据格式分析

> 本文分析 ZeroWAM 第一阶段(Video Expert 预训练)和第二阶段(Video + Action 联合训练)所需的训练数据文件结构与文件格式。结论来自 `ZeroWAM/docs/wam_plan.md`、FlowPilot 论文以及 `external/FlowPilot/` 的开源推理代码;FlowPilot 的训练代码与数据集尚未发布,因此下文格式是**依据模型输入契约反推的建议设计**,不是官方格式。
>
> 与 [new_arch.md](new_arch.md) 的关系:`new_arch.md` 定义的是从 RGB 视频清洗得到的第一阶段候选数据交付格式(`depth.npy + samples.npz + dataset.json`);本文补充模型侧的张量契约、第二阶段专家数据格式,以及仿真/真机 episode 的原始存储格式。两者共用同一套窗口样本语义。

## 0. 结论摘要

- **Phase 1** 每个训练样本只需要两项:**深度窗口** + **state-goal**。速度指令、上一版轨迹、动作 token 在预训练阶段被 attention mask 屏蔽。
- **Phase 2** 在 Phase 1 基础上增加三项:**`v_cmd`**、**上一版 Bernstein 轨迹 `prev_ctrl [8,3]`**、**专家动作标签 `action_free [5,3]`**。
- 深度窗口固定为 **9 帧 × 96×160**:1 个条件帧 + 8 个未来帧,间隔 0.2 s,覆盖 1.6 s。
- 动作使用 **7 阶 Bernstein 多项式**,`T=1.6 s`,8 个控制点;`b0..b2` 由当前 `p0,v0,a0` 硬约束,网络只预测 `b3..b7`(5×3)。
- 原始数据建议**按 episode 存 HDF5**,训练时按窗口索引采样;不要把大量重叠窗口重复落盘。
- 现有 ZeroWAM 采集格式(`data.csv` + 16-bit 深度 PNG + `target_points.csv`)可直接支撑 Phase 1 真机数据,但缺少 `v/a/j`、且为 15 Hz;Phase 2 需要仿真侧 30 Hz 专家轨迹与 SUPER 控制点。

## 1. 分析来源

### 1.1 三个直接来源

| 路径 | 内容 | 在本文中的作用 |
| --- | --- | --- |
| `/home/wzq/workspace/ZeroWAM/docs/wam_plan.md` | 三阶段 WAM 训练方案 | 定义 Phase 1/2 的语义、数据来源和训练目标 |
| `/home/wzq/workspace/ZeroWAM/misc/2608.00635v2.pdf` | FlowPilot 论文(8 页) | 给出数据金字塔、9 帧窗口、25 维 state-goal、Bernstein 动作、两阶段 attention mask 与 loss |
| `/home/wzq/workspace/ZeroWAM/external/FlowPilot/` | FlowPilot 仿真与推理代码(训练代码未发布) | 给出模型输入/输出的精确形状、归一化方式与动作基函数实现 |

### 1.2 代码依据

| 事实 | 依据 |
| --- | --- |
| 训练代码与数据集未发布 | `external/FlowPilot/README_zh.md:10` |
| 模型输入:`video_latent [B,48,3,6,10]`、`state_goal [B,25]`、`v_cmd [B]`、`noisy_free_coeffs [B,5,3]`、`prev_ctrl_pts [B,8,3]`、`prev_mask [B]` | `external/FlowPilot/flowpilot/models/flowpilot.py:71-100` |
| Action token 布局:state-goal(1)+v_cmd(1)+free coeffs(5)+prev(1)+registers(4)=12 | `external/FlowPilot/flowpilot/models/action_expert.py:10-27,71-108` |
| Bernstein 基:degree=7、T=1.6 s、48 路点、30 Hz;`b0..b2` 由 p/v/a 约束 | `external/FlowPilot/flowpilot/models/poly_action.py:47-134` |
| VAE 输入:深度 `[0,1]` → `[-1,1]` → 3 通道;latent `[48,T',H',W']`,`T'=(N-1)//4+1`,`H'=H//16` | `external/FlowPilot/flowpilot/models/vae_encoder.py:47-67` |
| 模型配置:z_dim=48、num_actions=5、latent_t=3、grid=6×10;Basis degree=7、T=1.6、48 路点、30 Hz | `external/FlowPilot/inference/runtime.py:131-147` |
| latent 缓冲区:`[1,48,3,6,10]` 与 `[1,5,3]` | `external/FlowPilot/inference/runtime.py:195-203` |
| 推理时 state-goal 归一化、constrained coeffs、free coeffs 反归一化 | `external/FlowPilot/inference/runtime.py:393-473` |
| state-goal 25 维的 body 系构造;`p0=0`、`vg=ag=0` | `external/FlowPilot/inference/state.py:21-69` |
| 深度 `1.0 = 20 m`,网络尺寸 96×160 | `external/FlowPilot/inference/depth_aug.py:10-13,50-70` |
| 30 Hz 轨迹采集字段:depths、waypoints `[N,12]`、state_goals `[N,25]`、goal、dt、frame_stride=6 | `external/FlowPilot/scripts/collect_phase2_trajectory.py:111-171` |
| 9 帧、stride 6、0.2 s 间隔、96×160 | `external/FlowPilot/scripts/replay_phase2_comparison.py:49-95` |
| 运行时参数:v_cmd、rollout_points、max_depth、camera pitch、深度噪声 | `external/FlowPilot/configs/runtime/rviz.py:17-46` |
| body 系由差分平坦性从 `v,a,j` 推导 | `external/FlowPilot/flowpilot/coords.py:149-168` |
| 训练目录目前只有占位 | `ZeroWAM/docs/dev_image.md:157-162`(`runtime/training` 仅 `.gitkeep`) |

### 1.3 现有数据格式参考

| 路径 | 用途 |
| --- | --- |
| `/home/wzq/workspace/ZeroFoundry/docs/new_arch.md:24-56` | 现有 Phase 1 候选交付格式:`depth.npy [T,96,160]`、`samples.npz(frame_indices/timestamps/state_goal)`、`dataset.json`;State `[16]` + Goal `[9]` = `[25]` |
| `/home/wzq/workspace/ZeroWAM/runtime/collection/tools/data_collection/data_saver.py:296-304,446-448` | 现有采集 `data.csv`:仅时间戳、位置、四元数、RGB/深度文件名,无速度/加速度/jerk |
| `/home/wzq/workspace/ZeroWAM/runtime/collection/configs/base.yaml` | 采集数据集、目标类型、任务组/执行/目标点配置 |

## 2. 模型输入契约

### 2.1 单样本张量

一个训练样本以时刻 `t0` 为中心,模型侧需要:

| 字段 | 训练张量 | 含义 | Phase 1 | Phase 2 |
| --- | --- | --- | --- | --- |
| `depth` | `[9, 96, 160]` | 条件帧 + 8 个未来帧,间隔 0.2 s | ✅ | ✅ |
| `state_goal` | `[25]` | body 系状态 + 目标 | ✅ | ✅ |
| `v_cmd` | scalar | 指令巡航速度(m/s),论文实验 3–10 | ❌ mask | ✅ |
| `prev_ctrl` | `[8, 3]` | 上一版轨迹的 Bernstein 控制点,当前 body 系,米 | ❌ mask | ✅(20% null) |
| `action_free` | `[5, 3]` | `b3..b7`,body 系,归一化后监督 | ❌ | ✅ |

模型内部:

- 深度 9 帧经冻结 Wan2.2 VAE 编码为 `[48, 3, 6, 10]` = 180 个 video token;
- 条件帧 latent 在去噪时被 teacher-force 固定(`inference/runtime.py:430-467`);
- video 输出头预测未来两帧 latent(`[B,48,2,6,10]`),动作解码器只输出 `[B,5,3]` 的自由控制点。

### 2.2 深度

- 原始深度单位为米;训练输入按 `depth01 = clip(depth_m / 20.0, 0, max_depth_m/20)` 归一化,`1.0` 代表 20 m。
- 网络分辨率统一为 **96×160**;FlowPilot 的相机 pitch 为 **-15°**,训练与采集必须一致。
- 无效/超距深度应按传感器真实行为处理(置最大距离或 NaN→最大值),不要在数据清洗时伪装成有效近距。
- VAE 输入形状 `[B,9,1,96,160]`,内部映射到 `[-1,1]` 并复制 3 通道。

ZeroFoundry 当前采集为 640×480(4:3)。导出时先中心裁剪到 5:3(640×384),再用 4×4 面积平均缩放到 96×160;输出内参随裁剪修正,该源尺寸下 `fx=fy` 时保持方形像素。非整数比例按实际覆盖面积重采样。无效深度(非有限或 ≤0)不参与深度均值;目标像素的有效面积权重 <0.5 时填 20 m(`1.0`),单帧中此类目标像素占比 >0.5 时丢弃窗口。这两个阈值不是同一个量;保留阈值边界值。训练与推理必须使用同一裁剪、重采样和无效深度规则;目标张量尺寸本身不强制中心裁剪。

### 2.3 state-goal(25 维)

```text
s = [p0(3), v0(3), a0(3), j0(3), q(4, wxyz), pg(3), vg(3), ag(3)]
```

当前开源实现的约定:

- 原点固定在当前机体位置,`p0 = [0,0,0]`;
- `v0/a0/j0` 从世界系旋转到 body 系;
- `q` 为 world ← body,四元数 `wxyz`,并保持标量部非负;
- `pg` 为目标位置在 body 系的相对向量;
- `vg = ag = 0`(当前实现不支持移动目标/终端速度)。

因此**原始数据只需要存目标位置**,不需要目标速度/加速度。body 系可用差分平坦性从 `v,a,j` 推导;真机也可用实测姿态,但训练与推理必须采用同一约定。

### 2.4 动作表示

7 阶 Bernstein,`T=1.6 s`,8 个控制点 `b0..b7 ∈ R³`:

```text
b0 = p0
b1 = b0 + T/7 * v0
b2 = 2*b1 - b0 + T²/42 * a0
```

`b0..b2` 由当前状态硬约束;网络只预测 `b3..b7`,即 `5×3` 动作 latent。展开后得到 30 Hz、48 个路点的 `p/v/a/j` 轨迹。训练时动作 loss 直接监督归一化空间中的自由控制点,不展开成路点。

### 2.5 两阶段的 attention mask

| token | 含义 | Phase 1 | Phase 2 |
| --- | --- | --- | --- |
| `Vc` | 条件帧 | ✅ | ✅ |
| `Vf` | 未来 video token | ✅ | ✅ |
| `P` | state-goal | ✅ | ✅ |
| `S` | speed command | ❌ | ✅ |
| `Tp` | previous trajectory | ❌ | ✅ |
| `A` | action token | ❌ | ✅ |

Phase 1 只做 world-modeling;Phase 2 全 token 联合 attention,视频 loss 与动作 loss 权重 `λ=1`。

## 3. Phase 1 / Phase 2 数据需求

### 3.1 Phase 1:Video Expert 预训练

- **训练目标**:仅 video flow-matching loss,学习未来深度预测。
- **数据来源**(论文三级金字塔):
  - IsaacLab:16 h,GPU 并行、几何/运动多样性;
  - Flightmare:8 h,照片级真实感与复杂结构;
  - 真机:2 h,真实传感器噪声、丢点、量程限制。
- **每个样本的字段**:`depth [9,96,160]` + `state_goal [25]`。
- **不需要**:`v_cmd`、`prev_ctrl`、专家动作。
- **采样要求**:窗口覆盖任意飞行轨迹;`t0` 之后必须有完整 1.6 s 未来帧;窗口不能跨 episode/转场/缺帧边界。
- **原始数据仍要记录世界系 `p,v,a,j,q` 和目标位置**,因为 `state_goal` 需要它们,即使模型不直接吃 pose。

### 3.2 Phase 2:Video & Action 联合训练

- **训练目标**:video loss + action loss,联合模仿专家轨迹。
- **数据来源**:
  - 你的计划:`IsaacLab + Diff Model + SUPER` 生成专家数据(`wam_plan.md:28`);
  - FlowPilot 论文:SUPER 专家轨迹**只在 forested Flightmare 环境**采集。
- **每个样本的字段**:`depth [9,96,160]` + `state_goal [25]` + `v_cmd` + `prev_ctrl [8,3]` + `action_free [5,3]`。
- **关键对齐要求**:9 帧未来深度必须**沿同一条专家轨迹渲染**,动作标签也必须来自这条轨迹的同一个 1.6 s 区间。视频和动作 supervised 的是同一个未来,否则联合训练没有意义。
- **上一版轨迹**:来自上一个 replan(推理按 0.2 s 重规划)的 8 个控制点,转换到当前 body 系;训练时以 0.2 概率替换为 null embedding。
- **混合数据建议**:给每个样本增加 `has_action` 掩码。若 Phase 2 仍想复用 Phase 1 的金字塔数据做 video loss,只对 `has_action=1` 的样本计算动作 loss;论文没有展开 batch 混合细节,这是工程上更稳妥的设计。

### 3.3 对比表

| 维度 | Phase 1 | Phase 2 |
| --- | --- | --- |
| 深度窗口 | ✅ | ✅ |
| state-goal | ✅ | ✅ |
| v_cmd | ❌ | ✅ |
| prev_ctrl | ❌ | ✅ |
| 专家动作标签 | ❌ | ✅ |
| 专家轨迹全程 | ❌ | 可选(审计/拟合) |
| RGB | ❌ | ❌ |
| 数据质量 | 任意轨迹 | 专家轨迹,未来帧与动作同源 |
| 主要来源 | 三级深度金字塔 | 有 SUPER 专家标签的仿真数据 |

## 4. 推荐文件结构

### 4.1 原始 episode(HDF5)

建议一个 episode 一个 HDF5,深度用 chunked dataset 存储;状态、目标、专家轨迹放在同一文件,便于随机切窗口。

```text
data/wam/raw/
├── isaaclab/{train,val}/<scene_id>/<episode_id>.h5
├── flightmare/{train,val}/<scene_id>/<episode_id>.h5
└── real/{train,val}/<date>/<episode_id>.h5
```

单个 `episode.h5`:

| 数据集/属性 | 形状 / 类型 | 内容 |
| --- | --- | --- |
| `attrs["meta"]` | JSON string | 完整元数据,见下 |
| `/depth` | `uint16 [N,96,160]` | 毫米;或 `float16 [N,96,160]` 米 |
| `/time` | `float32 [N]` | 秒 |
| `/state` | `float32 [N,12]` | 世界系 `p(3), v(3), a(3), j(3)` |
| `/quat` | `float32 [N,4]` | `wxyz`,world ← body |
| `/goal` | `float32 [3]` 或 `[N,3]` | 世界系目标位置 |
| `/v_cmd` | `float32 [1]` | 指令巡航速度 |
| `/expert/ctrl_pts_world` | `float32 [M,8,3]` | SUPER 原生 Bernstein 控制点 |
| `/expert/waypoints_world` | `float32 [M,48,12]` | 可选,审计/拟合用 |
| `/expert/replan_time` | `float32 [M]` | 每个 replan 对应的时刻 |
| `/expert/valid` | `bool [M]` | 专家轨迹是否通过质量检查 |
| `/expert/fit_residual` | `float32 [M]` | 若由路点拟合,记录残差 |

`meta.json` 至少包含:

```json
{
  "schema": "zerowam/wam-episode-v1",
  "source": "isaaclab | flightmare | real",
  "split": "train | val | test",
  "scene_id": "...",
  "map_seed": 7,
  "episode_id": "...",
  "fps": 30,
  "num_frames": 360,
  "depth": {
    "encoding": "uint16_mm",
    "height": 96,
    "width": 160,
    "max_range_m": 20.0,
    "camera_pitch_deg": -15.0
  },
  "state_frame": "world",
  "quat_order": "wxyz",
  "v_cmd_mps": 6.0,
  "has_expert": true,
  "expert": {
    "source": "super",
    "degree": 7,
    "T_s": 1.6,
    "replan_hz": 5
  }
}
```

设计理由:

- **深度统一到 96×160**,与网络输入一致;若要保留原始分辨率,另存原生深度,不要让训练侧再做隐式 resize。
- **状态存世界系 + 四元数**,预处理时再按 `get_body_frame(v,a,j)` 转 body 系;这样同一份 episode 可复用于不同 body 系约定。
- **专家轨迹存世界系原生控制点**,便于转换到任意当前 body 系,也便于复算 `prev_ctrl`。
- **记录 `scene_id/map_seed`**,用于按地图切分 train/val/test。

### 4.2 训练窗口

#### Phase 1

```text
depth        uint16/float16 [9,96,160]
state_goal   float32 [25]          # body 系,原始值
episode_id   str
t0           float32
source       uint8
has_action   uint8 = 0
```

#### Phase 2

```text
depth        uint16/float16 [9,96,160]
state_goal   float32 [25]
v_cmd        float32 [1]
prev_ctrl    float32 [8,3]         # 当前 body 系,米
prev_mask    uint8                 # 1=使用,0=null
action_free  float32 [5,3]         # 当前 body 系,米(原始值)
episode_id   str
t0           float32
source       uint8
has_action   uint8 = 1
```

窗口可以存为 `.npz`(单样本)`、WebDataset tar shard(流式训练)或 HDF5 分片。建议:

- Phase 1:在 episode HDF5 上**按需切窗口**,不物化重叠窗口;
- Phase 2:专家数据规模较小,可物化 shard 以简化训练 I/O;
- 如果训练 GPU 侧 VAE 编码成为瓶颈,可额外缓存冻结 VAE 的 latent;但缓存 latent 会失去深度噪声/丢点增广,需保留原始深度路径。

当前 ZeroFoundry 导出还会附带可选诊断字段:`dataset.json` 的 `preprocessing`、clip entry 的 `quality`,以及 `phase2_samples.npz` 的 `fit_position_error` / `fit_velocity_error` / `fit_acceleration_error`。这些字段不改变上面的核心张量契约,定义见 §6。

### 4.3 索引与统计量

```text
data/wam/
├── phase1/
│   ├── index.parquet          # episode_path, t0, source, split, has_action
│   └── stats/state_goal_stats.pt
├── phase2/
│   ├── index.parquet
│   ├── shards/                # 可选物化
│   └── stats/{action_stats.pt, coeff_stats.pt}
└── splits.json
```

归一化统计量沿用 FlowPilot 推理代码的 key,方便兼容:

- `action_stats.pt`:`sg_mean [25]`、`sg_std [25]`
- `coeff_stats.pt`:`free_mean [5,3]`、`free_std [5,3]`

注意:**不要直接复用 FlowPilot 发布的统计量**。ZeroWAM 的数据分布、坐标系和相机参数不同,应在自己的训练集上重新统计。

## 5. 窗口采样与预处理规则

### 5.1 时间窗口

- 条件帧 `t0`,未来帧 `t0+0.2, t0+0.4, ..., t0+1.6`(共 9 帧)。
- 原始 30 Hz:stride 6;原始 15 Hz(现有采集):stride 3。
- 训练窗口可按 stride 1/3/6 采样;最后 1.6 s 内没有完整未来帧的 `t0` 丢弃。
- 窗口不能跨 episode、镜头切换、缺帧或轨迹失败边界。

### 5.2 state-goal 构造

对每个窗口的 `t0`:

1. 从 episode 读取世界系 `p0,v0,a0,j0,q`;
2. 用差分平坦性或实测姿态得到 body 系旋转 `R_wb`;
3. `p0_body = 0`,`v/a/j` 旋转到 body 系;
4. `pg_body = R_bw @ (pg_world - p0_world)`;
5. `q` 保持 `wxyz`、标量部非负;
6. `vg = ag = 0`;
7. 用训练集统计量归一化。

### 5.3 动作标签

对每个 replan 时刻 `t0`:

1. 读取该时刻 SUPER 的 Bernstein 控制点(世界系);
2. 转到当前 body 系;
3. 检查 `b0..b2` 是否与当前 `p0,v0,a0` 一致;若 SUPER 原生多项式就是状态约束的,直接取 `b3..b7`;
4. 如果只拿到路点,离线拟合 7 阶 Bernstein,记录拟合残差并过滤超阈值样本;
5. 用 `free_mean/free_std` 归一化后作为动作监督目标。

### 5.4 上一版轨迹

- `prev_ctrl` = 上一个 replan 的 8 个控制点,转到当前 body 系;
- 第一个 replan 或轨迹中断时 `prev_mask=0`;
- 训练时按 0.2 概率强制 `prev_mask=0`,对应论文的 classifier-free 训练。

### 5.5 数据切分

- 按 `scene_id` / `map_seed` 切分,不要按窗口或 episode 随机切;同一地图的窗口会泄漏。
- 论文的评测使用训练阶段从未见过的随机地图,训练/评测地图不复用。
- `splits.json` 应固定并随数据集版本冻结。

## 6. 与现有 ZeroWAM / ZeroFoundry 采集格式的映射

现有采集产物(`runtime/collection/tools/data_collection/data_saver.py:296-304`):

```text
data.csv         # 时间戳, 位置xyz, 四元数xyzw, RGB文件名, 深度文件名
depth_images/front/*.png   # 16-bit, 毫米
target_points.csv          # 目标位姿
```

可直接映射到 Phase 1 的字段:

| 现有字段 | 映射后 | 说明 |
| --- | --- | --- |
| `data.csv` 时间戳 | `/time` | 秒 |
| `data.csv` 位置 | `/state[:,0:3]` | 世界系 |
| `data.csv` 四元数 | `/quat` | 现有为 `xyzw`,需转 `wxyz` |
| `depth_images/front/*.png` | `/depth` | 16-bit 毫米;中心裁剪到 5:3 后面积平均到 96×160;无效→20 m |
| `target_points.csv` 位置 | `/goal` | 位姿中的位置部分 |

主要缺口:

1. **没有速度/加速度/jerk**。`state_goal` 需要 `v0,a0,j0`;只能从位姿有限差分,15 Hz 下 jerk 噪声很大。建议在 `data.csv` 增加 odom twist 的 `vx,vy,vz`,以及 `ax,ay,az,jx,jy,jz`;至少记录速度。
2. **15 Hz 而非 30 Hz**。Phase 1 可用 stride 3 切 0.2 s;Phase 2 的仿真专家数据建议 30 Hz,或直接存 SUPER 多项式。
3. **深度未统一到 96×160**,且未按 `/20 m` 归一化。
4. **没有相机 pitch/外参**。FlowPilot 使用 `-15°`,必须记录并与推理对齐。
5. **真机没有专家动作标签**,只能进 Phase 1,不能直接进 Phase 2。
6. 现有 `new_arch.md` 的 Phase 1 候选格式(`depth.npy + samples.npz + dataset.json`)已经符合 9 帧/`state_goal [25]` 契约,但其 State 是 `camera_proxy` 且 `training_eligible=false`;正式训练前仍需确认相机状态到 ZeroWAM 所需状态定义的适配。

当前 gsplat 相机为 640×480、`fx=fy=618.6`(约 54.7°×42.4°),光轴沿机体 +x、无下俯;上述 FOV 为裁剪前的原始相机。中心裁剪会缩小有效垂直 FOV,以导出 `crop` 和 `output_K` 为准。FlowPilot 为原生 160×90、pitch -15°,当前用 `INTER_LINEAR` resize 到 160×96;复用权重前需评估这项相机/预处理差异。

导出包还包含以下可选诊断字段(不改变上述核心张量契约):

| 位置 | 字段 | 说明 |
| --- | --- | --- |
| `dataset.json` | `preprocessing` | revision、裁剪/重采样约定、深度上限、两级阈值和实际生效的 `allow_legacy_assumed` |
| clip entry | `quality` | render pose 验证来源、Phase 1 接收策略;`legacy_assumed` 不等于 verified |
| `phase2_samples.npz` | `fit_position_error [K]` | float32,拟合采样点上的最大位置欧氏误差,m |
| `phase2_samples.npz` | `fit_velocity_error [K]` | float32,最大速度欧氏误差,m/s |
| `phase2_samples.npz` | `fit_acceleration_error [K]` | float32,最大加速度欧氏误差,m/s² |

legacy 采集默认拒绝;只有导出 JSON config 的 `allow_legacy_assumed=true` 才允许其进入 Phase 1,且始终不能用于 Phase 2。残差表只覆盖通过 `fit_action` 阈值的样本,不能代表被拒绝窗口的误差分布。

建议流水线:

```text
现有采集/仿真输出
  → 转换为 wam-episode-v1(补齐 v/a/j、goal、v_cmd、meta)
  → 预处理:body 系 state_goal、Bernstein 拟合、prev_ctrl、统计量、split
  → Phase 1 / Phase 2 窗口索引
  → 训练 dataloader
```

## 7. 数据量与存储估算

- Phase 1:16 h + 8 h + 2 h = 26 h;30 Hz 约 281 万帧。
- `96×160` uint16 单帧约 30 KB,未压缩约 **86 GB**;PNG/HDF5 压缩后通常明显更小。
- 若把 9 帧窗口全部物化(按 10 Hz 采样,约 94 万窗口),每窗口约 270 KB,会膨胀到 **250 GB+**,因此应优先在 episode 上按需切窗口。
- Phase 2 的专家数据量论文未给小时数;按 SUPER 轨迹条数预算,动作标签本身很小,主要存储压力仍在深度。

## 8. 落地清单(最小版本)

1. 定义两个 schema:`zerowam/wam-episode-v1`(原始 episode)和 `zerowam/wam-window-v1`(训练窗口)。
2. 仿真/真机采集器按 episode HDF5 写出 `depth + state(p,v,a,j) + quat + goal + v_cmd + expert/ctrl_pts_world`。
3. 预处理脚本负责:
   - `state_goal = build_state_goal(...)`(body 系 25 维);
   - 专家轨迹 → 当前 body 系 → `b3..b7`;
   - 由上一 replan 的 8 控制点构造 `prev_ctrl`,训练时 20% 置 null;
   - 计算 `sg_mean/std`、`free_mean/std`;
   - 按 `scene_id/map_seed` 切 train/val/test。
4. Dataloader 分别输出:
   - Phase 1:`(depth, state_goal)`;
   - Phase 2:`(depth, state_goal, v_cmd, prev_ctrl, prev_mask, action_free)`。
5. 写校验脚本:检查形状/dtype、时间单调、四元数单位化、深度范围、动作重构误差、未来深度与动作轨迹的一致性。

## 9. 风险与待确认事项

1. **训练代码未发布**:窗口 stride、数据混合比例、真机 state-goal 生成方式、null-prev 具体实现等细节未知,需要自行确定并记录。
2. **计划与论文的 Phase 2 数据来源不一致**:`wam_plan.md` 用 IsaacLab + Diff Model + SUPER;论文的 SUPER 专家轨迹只在 forested Flightmare 采集。格式可以复用,但领域差距和动作质量需要单独验证。
3. **真机 state 质量**:现有采集只有位姿;差分得到的 `a/j` 噪声大,且相机位姿与无人机机体姿态存在安装/pitch 差异。
4. **Phase 1 的 state-goal 依赖**:P token 是激活的,因此纯互联网视频(无状态/无目标)不能直接填满 25 维;若要扩展,需要显式设计 mask 或伪标签。
5. **Phase 2 的 video-action 对齐**:未来深度必须沿专家轨迹渲染;不能用随机飞行深度配另一条专家动作。
6. **归一化统计量**:必须在 ZeroWAM 自己的训练集上重新统计,不能直接复用 FlowPilot 的 `action_stats.pt`/`coeff_stats.pt`。
7. **地图泄漏**:必须按地图/场景切分,不能按 episode 或窗口随机切。
8. **目标速度/加速度**:当前实现 `vg=ag=0`,若未来支持移动目标,需扩展原始数据和模型输入。

## 10. 参考文件清单

### 直接分析对象

- `/home/wzq/workspace/ZeroWAM/docs/wam_plan.md`
- `/home/wzq/workspace/ZeroWAM/misc/2608.00635v2.pdf`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/README_zh.md`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/README.md`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/flowpilot/models/flowpilot.py`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/flowpilot/models/action_expert.py`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/flowpilot/models/poly_action.py`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/flowpilot/models/vae_encoder.py`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/flowpilot/coords.py`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/inference/runtime.py`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/inference/state.py`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/inference/depth_aug.py`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/scripts/collect_phase2_trajectory.py`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/scripts/replay_phase2_comparison.py`
- `/home/wzq/workspace/ZeroWAM/external/FlowPilot/configs/runtime/rviz.py`

### ZeroWAM 仓库上下文

- `/home/wzq/workspace/ZeroWAM/docs/dev_image.md`
- `/home/wzq/workspace/ZeroWAM/docs/evaluation.md`
- `/home/wzq/workspace/ZeroWAM/runtime/collection/tools/data_collection/data_saver.py`
- `/home/wzq/workspace/ZeroWAM/runtime/collection/configs/base.yaml`

### ZeroFoundry 现有文档

- `/home/wzq/workspace/ZeroFoundry/docs/new_arch.md`
- `/home/wzq/workspace/ZeroFoundry/pipelines/scene2data/tools/data_collection/data_saver.py`

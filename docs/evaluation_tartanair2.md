# TartanAir V2 真值验证方案

**状态：已完成测试（2026-12-06）。** 40 次主推理、2 次有效重复及最终真值分析完成；结果与限制见第 10 节。未训练 ZeroWAM，未 commit 或 push。

**目标：** 使用已下载的 RGB、深度真值和相机位姿，比较 A（ViPE）与 B（Pi4）的米制精度、生成数据质量、处理时间和显存，补充此前无真值视频的几何一致性诊断。

**方法：** 按“数据与坐标校验 → 小规模校准 → 冻结协议 → 留出场景比较 → 候选窗口检查”执行。模型只读取相同 RGB 与时间表，真值由独立评估器读取。沿用 NumPy、OpenCV、PyTorch 及现有独立模型进程，不新增模型或训练步骤。

**依据：** 用户本轮要求、[原评估方案](evaluation.md)、[数据集说明](dataset.md)、[TartanAir 官方模态与编码](https://tartanair.org/modalities.html)、[官方工具](https://github.com/castacks/tartanairpy)。原评估代码位于 `/home/wzq/workspace/ZeroFoundry-phase1-evaluation`，尚未合并到当前工作区；执行时继续使用该工作树，不假定当前分支已有相同代码。

后续实现按 `superpowers:executing-plans` 逐项验证；本计划不要求 subagent，不包含提交步骤。

## 1. 范围与已有数据

远程输入：`2a100:/inno/datasets/tartanair2/<environment>/Data_hard/`。此前只读检查发现，每个环境包含 `image_lcam_front.zip` 和 `depth_lcam_front.zip`，包内附 `pose_lcam_front.txt`。

| 环境 | 轨迹数 | RGB/深度配对帧数 | 本轮角色 |
| --- | --- | --- | --- |
| ArchVizTinyHouseDay | 7 | 500 | 校准环境 |
| AbandonedFactory | 9 | 4700 | 校准环境 |
| OldTownFall | 3 | 1409 | 正式比较环境 |
| SeasideTown | 8 | 3463 | 正式比较环境 |
| Supermarket | 7 | 3752 | 正式比较环境 |
| 合计 | 34 | 13824 | 5 个环境 |

已核验：34 条轨迹的 RGB/深度成员配对、连续帧号、位姿行数与四元数，以及全部归档的 SHA256。本轮所选 1960 帧完整解码与无损共享输入复核通过；官方工具及校准重投影确认 Z-depth 与坐标转换。未选中的图像没有逐文件解码或验证 CRC；模型实测见第 10 节。

比较方案：

| 方案 | 固定配置 | 输出 |
| --- | --- | --- |
| A：ViPE | `default`；关键帧 `unidepth-l`；后处理 `adaptive_unidepth-l_svda` | 完整深度、相机轨迹、内参 |
| B：Pi4 | 几何分支，不传 `query_frame`；本地既有权重 | `local_points.z * metric_scale`；位姿平移乘相同尺度 |

C（Pi4 + 独立 VDA）暂不纳入首轮。若后续增加，另建协议版本，不改变本轮 A/B 排名。

## 2. 样本选择与冻结

采用有界片段，而非立即运行全部轨迹全长：先验证适配，再用全部留出轨迹减少单片选择偏差；全长压力测试另行安排。

### 校准组：2 个片段

- `ArchVizTinyHouseDay/Data_hard/P000`：帧 `000000–000059`，60 帧、6 秒采样区间。
- `AbandonedFactory/Data_hard/P000`：帧 `000020–000119`，100 帧、10 秒采样区间。
- 两个环境的其他 14 条轨迹暂不使用，也不进入正式比较。校准仅检查解码、坐标、单位、数值稳定性与展示，不调整模型权重。

### 正式比较组：18 个片段

- OldTownFall：`P000–P002`，3 条。
- SeasideTown：`P000–P007`，8 条。
- Supermarket：`P000–P006`，7 条。
- 每条取帧 `000020–000119`，共 100 帧；不根据任何模型输出更换片段。

总计 20 个片段、1960 个不同时间点，每个方案运行一次，共 40 次主推理。短房屋片段单列，不和 10 秒片段直接合并计算成本。

输入规则：

- 原生 10 Hz，`timestamp = original_frame_index / 10`；按轨迹、数值帧号排序，不依赖 ZIP 成员顺序。
- 只读取需要的 ZIP 成员，不默认解压全部 11 GB 数据，也不重新下载已有权重。
- RGB 从 640×640 等比例缩放到 512×512，BGR→RGB，保存无损共享输入及真实帧号。两组必须消费完全相同的像素。
- 深度按官方四通道 PNG → little-endian float32 解码；禁止 BGR→RGB 重排深度字节，禁止读取彩色展示图。
- GT 深度/有效 mask 用最近邻像素中心对应（OpenCV `INTER_NEAREST_EXACT`）映射到统一网格；不在边界插值出虚假深度。RGB 使用 `INTER_AREA`。
- 图像变换采用 `u' = s*(u+0.5)-0.5`，本轮 `s=0.8`；内参同步转换，并用投影测试核对主点。
- RGB/时间表与 GT 放在不同目录；模型 worker 只接收 RGB 输入目录，不传 GT 深度、位姿或内参。GT 内参仅供评估和参考坐标转换。
- 参考合同：`gt.npz` 包含 `depth: float32[T,512,512]`、`valid: bool[T,512,512]`、`camera_to_world: float64[T,4,4]`、`intrinsics: float64[T,3,3]`、`timestamps: float64[T]`、`source_frame_indices: int64[T]`；`valid` 表示基础有限正值，20/80m 范围 mask 在评分时分别生成。共享输入为 uint8 RGB `[T,512,512,3]`、相同时间表及 10 FPS 无损视频，禁止使用默认 30 FPS 的图像目录流。
- 保存 ZIP SHA256、成员名/CRC、源帧号、原始/转换后尺寸及共享输入 SHA256；缺帧或损坏片段记录失败，不插帧、补帧或替换为其他轨迹。

## 3. 深度、位姿与对齐合同

### 深度

- 统一为正向相机 Z-depth，单位米。执行前必须对照官方工具确认本批数据的 depth 是 Z-depth 还是 range；若为 range，先按相机射线转换。定义未确定时停止精度评估。
- 以 GT 定义公共像素集合：主表 `0 < GT <= 20m`，扩展表 `0 < GT <= 80m`，另报 `(20m,80m]` 分层结果。
- 非有限、非正和超过对应范围的 GT 不参与该表；另报排除比例。没有语义真值时不声称已精确识别天空，远距离阈值只代表评估范围。
- 预测深度保留原始数值，不预先裁到 20/80 米，不逐帧缩放或按 GT 补洞。训练归一化另做。

### 位姿

- 统一为相机 camera-to-world `[T,4,4]`、米制平移、正规旋转矩阵。
- 按官方工具确认 `pose_lcam_front.txt` 的方向、四元数顺序、NED 与 OpenCV 相机轴关系，不根据字段数量猜约定。
- 校验已知平移/90°旋转、相机基向量、单位深度平面投影，以及 GT 深度与 GT 相对位姿的投影方向；未通过则停止比较。
- Pi4 的深度与平移使用同一 `metric_scale`。GT 的单一坐标变换同时用于深度几何、位姿与状态，不为不同指标单独修正尺度。

### 原生尺度与形状误差分开

1. 主结果使用模型原生米制深度，轨迹只允许刚性 SE(3) 坐标对齐，不拟合尺度。
2. 补充结果允许每片段一个 Sim(3) 变换，仅说明轨迹形状；若展示尺度对齐深度，使用该同一尺度因子，另列结果。
3. 禁止逐帧拟合尺度、用 GT 重新优化轨迹，或将对齐后的分数写成原生米制精度。
4. 全段 GT 对齐仅用于离线评分，不反馈模型，也不能声称所得状态严格在线可得。

## 4. 指标与失败口径

| 角度 | 指标 | 统计规则 |
| --- | --- | --- |
| 深度精度 | AbsRel、RMSE、δ1（比值 < 1.25）、预测有效覆盖率 | 分别报告 0–20m、0–80m、20–80m；GT 集合固定 |
| 轨迹精度 | ATE RMSE；0.2s/0.8s 的 RPE 平移与旋转；Sim(3) 尺度因子 | SE(3) 主表与 Sim(3) 补充表分开；10 Hz 对应间隔 2/8 帧 |
| 组合一致性 | 独立 RGB 对应重投影、时序深度一致性及支持覆盖率 | 作为补充，不替代 GT 深度和轨迹误差 |
| 状态派生 | 速度、加速度、jerk、姿态及局部未来终点误差 | GT 位姿通过相同历史拟合器生成派生参考，不称独立传感器状态真值 |
| 训练候选 | 时间/数值合同窗口数、每窗口 GT 深度误差、20m 饱和率 | 不把“合同通过”写成“质量验收合格” |
| 运行成本 | 模型冷启动、推理阶段、进程总耗时、峰值设备显存、CPU RSS、输出大小、失败数 | 准备数据/下载依赖/独立评估耗时另列；报告每分钟输入成本 |

关键规则：

- 无效预测在 GT 有效集合上的 δ1 计为错误；AbsRel/RMSE 在预测有效部分计算时，必须同时报告覆盖率，并补充 A/B 共同有效集合的配对误差。空集合记 `not_evaluated`，不记零误差。
- 直接深度 GT 比较和轨迹比较不需要 Pi4 拟合针孔内参，不能因为此前的 2 px 拟合检查失败而排除这些主指标。
- 使用预测内参的组合重投影仍需检查投影合同；缺投影时只缺该项指标，不中止深度/轨迹评分，也不剔除该片段。
- 预测非有限、形状或帧号不一致、尺度缺失、超时、OOM 均保留失败行；不能只汇总成功片段。失败不会产生优秀精度分数。
- 主表逐片段列出，再在环境内对轨迹等权、环境之间等权汇总，不按像素数或窗口数加权。
- 可在 3 个固定正式环境内按轨迹做分层配对 bootstrap，固定 seed=0、2000 次，报告 95% 区间；区间仅描述这三个环境内的轨迹差异，不代表跨所有环境的泛化。
- 核查 A/B 训练数据与官方数据划分，记录 `known_seen / known_unseen / unknown`。即使输入未用 GT，也不能将未知训练暴露的结果称为零样本泛化证明。

## 5. State–Goal 与训练窗口

- 原生 10 Hz 下，每个九帧窗口取 `[i,i+2,...,i+16]`，覆盖 1.6 秒；不沿用旧 15 Hz 的三帧步长。
- State 采用当前及过去 0.5 秒的三次局部拟合，预测轨迹与 GT 轨迹采用同一算法；历史不足不导出。jerk 是数值求导参考，不是真实传感器测量。
- `p0=0`，运动导数与未来终点转换到当前相机局部坐标；保留 25 维字段顺序及 wxyz 四元数约定。姿态比较用旋转角误差，不直接比较四元数符号。
- `Goal` 为 `t+1.6s` 的轨迹终点，仍标记 `hindsight_terminal`。参考 Goal 使用对应 GT 终点；不冒充原始导航任务目标。
- 首轮先算完整 GT 指标，不用质量阈值筛掉难例。逐窗口报告误差分布；若后续需要质量准入阈值，必须先在校准组冻结，再另开分析版本，不能根据正式结果调参。
- 训练候选深度为 96×160、`clip(depth/20m,0,1)`，同步处理有效 mask；无效值不得通过裁距变成合法值。保持 `camera_proxy`、`training_eligible=false`。
- 没有投影合同或尺度不明确时，只保留可评分的原始结果，不强制导出训练候选。GT 参考不混入模型伪标签训练包。

## 6. 资源与运行预算

- 使用同一张 A100 40 GB，A/B 串行执行；启动前核对 GPU PID 与可用显存，运行中记录外来 PID 和显存。
- 每片段单方案最多 1800 秒。只对瞬时 I/O/进程失败同配置重试 1 次，保留原回执；OOM 不自动降配。
- 若 512×512 的校准片段 OOM，停止该版本；如需降为 384×384，A/B 共同另建新批次，不混合排名。
- 权重、源码 commit/dirty 状态、依赖版本、精度、种子与归一化合同先冻结。VDA Small 的 vendored 输入必须为 float32 RGB `[0,1]`；Pi4 为 `[B,T,3,H,W]` 浮点 RGB `[0,1]`。
- 冷启动与预热性能分开：在正式组首个固定片段 `OldTownFall/P000` 上，两组各额外运行一次独立进程，单列缓存已预热的重复运行结果；不挑最快结果替换主测。若测模型常驻吞吐，需要另加明确实验，不冒称已由第二次进程运行得到。
- 资源竞争或监控失败记 `resource_interfered / monitor_failed`，不归因于方案自身 OOM；不终止其他用户任务。

## 7. 最小结果结构

```text
/inno/datasets/evaluation/tartanair2_gt/<evaluation_id>/
├── protocol.json                 # 配置、划分、预算、版本与身份
├── inputs.jsonl                  # ZIP成员、帧号、时间表及输入哈希
├── inputs/<clip_id>/             # 仅RGB、时间表与模型所需元信息
├── reference/<clip_id>/gt.npz    # GT深度/mask/位姿/内参，仅评估器读取
├── predictions/{A,B}/<clip_id>/  # 数值预测、日志与成本回执
└── analyses/<analysis_id>/
    ├── reports/
    │   ├── per_clip.csv         # 全部片段与成功/失败状态
    │   ├── summary.json         # 环境等权汇总与配对比较
    │   ├── failures.jsonl
    │   └── comparison.md
    └── training/{A,B}/           # 最小候选，不包含GT或完整视频副本
```

只缓存选定成员，不复制完整 ZIP、权重、全帧 JPEG、PLY 或 viewer 数据。可视化固定选首/中/尾帧。模型/输入配置变化使用新 `evaluation_id`；只重算指标时使用新 `analysis_id` 并保存规则，不覆盖旧结果。

## 8. 后续实现任务与验收

以下为本次已完成的实现与验收记录。核心数值合同先添加失败测试再实现；未修改第三方模型算法。

### 任务 1：数据读取与冻结

已新增 `pipelines/video2data/scripts/validation/phase1_evaluation/tartanair.py`，提供 `inspect_archives(root)`、`prepare_reference_clip(spec, output, source_root)`；输入为 ZIP/轨迹/帧区间，输出为分离的 RGB 输入和第 3 节标准化 GT。

- [x] 测试乱序 ZIP、错误 PNG 编码、缺帧/缺 pose、错误位姿行数和重复帧号；验证读取结果按数值帧号排序。
- [x] 对固定 20 片段核验归档、哈希、配对、完整解码与相机/深度定义。异常时不替换样本，输出阻塞或失败原因。
- [x] 验证两组共享 RGB 哈希一致、模型输入目录不含 GT、10 Hz 时间间隔与内参变换正确。
- [x] 验收：1960 帧选择与角色表完全一致，源 ZIP 不变；未确定几何定义则不得进入评分。

### 任务 2：真值指标与回归测试

已新增 `pipelines/video2data/scripts/validation/phase1_evaluation/ground_truth.py`，提供 `evaluate_depth(prediction, reference)`、`evaluate_trajectory(prediction, reference)`、`evaluate_state_goal(prediction, reference)`，返回指标、分母、覆盖率和缺项原因。

- [x] 用已知深度验证完美预测为零误差；固定 2 倍尺度使原生深度/SE(3) 轨迹误差增大，而 Sim(3) 形状误差可归零并报告相应尺度。
- [x] 测试轴向变换、90°旋转、四元数正负等价、整体坐标系偏移、时间错一帧以及深度/轨迹不同尺度；错误约定不得悄悄获得好分数。
- [x] 测试 NaN/inf、无效预测、空 GT 集合、超过 20/80m 的 GT、失败片段分母和环境等权汇总。
- [x] 测试缺失预测内参只影响组合重投影，不影响直接深度 GT 与轨迹指标。
- [x] 验收：数值例子与手算一致，GT 不进入模型或后处理优化。

### 任务 3：接入现有运行与导出

修改 `worker.py`、`adapters.py` 和 `pipelines/video2data/scripts/validation/evaluate_phase1_data.py`，新增 `tartanair_report.py`；复用既有输入合同、导出器与独立进程资源回执，保留旧 `analyze.py` 的无真值协议。

- [x] 增加 TartanAir 10 Hz 输入模式和 A/B-only 预检；旧预检强制要求 `A/B/VDA`，旧采样默认 15 Hz，不能直接照搬。
- [x] 接入 GT 评分和逐方案失败隔离；只在对应指标需要投影时检查预测内参。
- [x] 核验 10 Hz 的 0.2/0.8 秒帧对，以及九帧、1.6 秒训练窗口；保持只读历史求导。
- [x] 验证未验证尺度不导出、无效 mask 不丢失、NaN 不因裁距变成 1、GT 不混入伪标签、移动最小训练目录后仍可加载。
- [x] 验收：原视频试评估回归测试通过；A/B 接口与旧协议不混用，预检及校准通过后启动正式推理。

### 任务 4：校准、主测与报告

- [x] 先运行 2 个校准片段，人工核查数值深度、轴向、时间、位姿对齐与展示；冻结 `protocol.json`，正式环境尚未用于调参。
- [x] 在同一 GPU 串行运行 18 个正式片段的 A/B，并完成第 6 节两次额外缓存预热检查。
- [x] 为 40 次主测及 2 次重复运行分别保留回执；原始结果、补充尺度对齐结果与失败完整报告。
- [x] 核验候选 `[B,9,1,96,160]`、`[B,25]`、饱和率和真值误差分布，不启动 ZeroWAM 训练。
- [x] 验收：报告逐环境深度/轨迹/窗口误差、速度和显存取舍；不能用一项指标替代整体结论。

测试文件为 `pipelines/video2data/tests/test_tartanair_ground_truth.py`，并继续运行现有 `test_phase1_evaluation.py`。本次已执行的针对性测试命令：

```bash
cd /home/wzq/workspace/ZeroFoundry-phase1-evaluation
PYTHONPATH=pipelines /home/wzq/workspace/ZeroFoundry/.venv/bin/python -m pytest \
  pipelines/video2data/tests/test_tartanair_ground_truth.py \
  pipelines/video2data/tests/test_phase1_evaluation.py -q
```

Review focus：GT编码/坐标错误、原生尺度被对齐掩盖、预测无效像素被静默剔除、10 Hz 被重复采样、投影检查误阻断直接深度评分、模型读取 GT、资源干扰和失败结果被遗漏。以上分别由任务 1–4 的测试和回执验收覆盖。

## 9. 选型与停止条件

优先比较原生米制深度和 SE(3) 轨迹误差，再看窗口误差与饱和率，最后比较处理时间和显存；同时保留覆盖率，不任意加权为总分。

- B 若在留出环境的原生精度、覆盖率和状态派生上不劣于 A，且成本更低，优先 B。
- A 若米制尺度、轨迹或候选窗口质量有稳定优势，或 B 的显存超出实际预算，优先 A。
- 精度、覆盖与成本各有优势时，给出适用场景和 Pareto 候选，不强行宣布统一胜者。
- GT 定义或坐标不明确、样本损坏、校准失败时停止对应阶段；不得用调尺度、换片或补零掩盖问题。
- 深度/轨迹真值验证仍不能证明真实 FPV 泛化、原始任务 Goal、训练收益或闭环导航效果。没有独立 State 传感器真值的指标必须标为派生参考。

## 10. 实测结果（2026-12-06）

**已完成：20 个片段、1960 帧，40 次主推理及 2 次有效重复均成功；最终评分 40 行、失败 0 行。** 原始 ZIP 未改动，模型仅使用 RGB 和时间表；未训练 ZeroWAM。

正式组为 OldTownFall 3 段、SeasideTown 8 段、Supermarket 7 段，每段 100 帧、10 Hz、512×512。以下按环境内轨迹等权、三个环境等权汇总，校准组不计入。

| 指标 | A：ViPE | B：Pi4 |
| --- | ---: | ---: |
| 10秒片段独立进程耗时（s） | 73.5574 | 33.2214 |
| 设备峰值显存的环境均值（GiB） | 12.0988 | 13.7441 |
| 原生深度 AbsRel，GT≤20m ↓ | 0.3890 | 0.2498 |
| 原生深度 RMSE（m）↓ | 3.1062 | 2.1231 |
| δ1（%，GT≤20m）↑ | 47.4950 | 58.9867 |
| 范围内预测有效覆盖率（%）↑ | 100.0000 | 100.0000 |
| 原生尺度轨迹 ATE RMSE（m）↓ | 8.5202 | 1.4964 |
| Sim(3) 后轨迹 ATE（m，补充）↓ | 0.2273 | 0.0735 |
| 同一 Sim(3) 尺度修正后的深度 AbsRel（补充）↓ | 0.3006 | 0.0438 |
| 速度派生参考 RMSE（m/s）↓ | 4.2164 | 1.1974 |
| 局部未来终点参考 RMSE（m）↓ | 8.2198 | 1.0977 |

耗时为已具备依赖和权重缓存的独立进程总耗时，不代表磁盘完全冷缓存或模型常驻吞吐；A 约 67.9–84.8s，B 约 32.2–36.3s。设备峰值最大值为 A 13.624GiB、B 13.747GiB。两个现有环境分别为 A PyTorch 2.9.0+cu128、B PyTorch 2.12.1+cu126，因此成本结论针对本次部署配置。ViPE 的 model_run 阶段包含延迟模型加载，Pi4 的该阶段包含输入张量准备/传输和 forward，不能直接将二者当作纯 forward 对比。

### 逐环境原生精度

| 环境 | A 深度 AbsRel | B 深度 AbsRel | A 轨迹 ATE m | B 轨迹 ATE m |
| --- | ---: | ---: | ---: | ---: |
| OldTownFall | 0.5494 | 0.3141 | 3.1068 | 1.9958 |
| SeasideTown | 0.3310 | 0.1453 | 21.5908 | 0.9337 |
| Supermarket | 0.2866 | 0.2899 | 0.8629 | 1.5597 |

### 如何理解差异

- **B 更快，深度多数片段更准，显存略高。** 18 段中 13 段的原生近距深度 AbsRel 低于 A；这只是逐片段补充诊断，主表仍按冻结协议汇总。
- **A 的典型轨迹/State 更好，但存在严重失效。** 18 段未加权的 ATE 中位数为 A 0.491m、B 1.563m；A 在 12/18 段的 ATE 更低。速度参考 RMSE 中位数为 A 0.315m/s、B 1.038m/s。
- **A 的均值被异常片段明显拉高。** SeasideTown/P001 的原生 ATE 为 168.304m；ViPE 原生轨迹长 649.09m，GT 为 27.73m，适配器输出与原生位姿逐元素一致。按官方保存代码确认原生文件即 OpenCV camera-to-world，没有遗漏待应用的尺度字段。此片段按预定协议保留，没有删除或换片。
- **两组的米制尺度都不能直接假定准确。** B 的单片段轨迹 Sim(3) 修正尺度范围 0.678–1.110；修正后的深度 AbsRel 很低，不等于原生米制精度。A 的对应范围 0.0239–1.116，包含上述严重异常。
- **深度/轨迹平均优势还不够稳定。** B−A 的 AbsRel 配对差为 −0.1392，95% CI [−0.3132, 0.0120]；ATE 差为 −7.0238m，CI [−21.2580, 0.8684]，均跨 0。不能据此声称 B 在所有环境稳定优于 A。
- **远距/天空仍需检查。** 主表只评分 GT≤20m 的像素。例如 SeasideTown/P001 仅 19.9% 像素进入主表；预览中 B 把部分海天远区估为近距，主表不会惩罚 GT>20m 区域的这种错误。范围外不能当成已经验证正确，导出裁距也不能消除预测假近距。

**选型：没有统一胜者。** 当前配置下，B 更适合优先考虑处理速度和深度的流程；A 在典型轨迹与 State 派生上更有优势，但必须检测和剔除严重失效。用于 ZeroWAM 前仍需尺度、异常轨迹及远距区域的质量准入，不能将本轮候选全部直接用于正式训练。

### 候选文件及核验

- A/B 均有 1540 个时间与数值合同窗口；实际导出 A 1540、B 1509，正式组分别为 1422、1391。B 的 OldTownFall/P002 和 SeasideTown/P005 因既有投影适用性检查减少 23/8 个窗口，未影响直接 GT 评分。
- 40 个候选叶目录均经实际复制到临时目录后加载检查，只有 `depth.npy`、`samples.npz`、`dataset.json`；没有 GT、完整 RGB 视频或点云副本。
- 深度批次 `[B,9,1,96,160]`，State–Goal `[B,25]`；被窗口引用的深度有限且在 [0,1]，相邻采样间隔 2 帧，State 数值有限。
- 全部保留 `camera_proxy`、`hindsight_terminal`、`training_eligible=false`；窗口数不等于质量合格数。
- 最终回归：**1023 passed、2 skipped、33 subtests passed**；随后补充缺失 pose 和四元数正负等价边界测试，针对性回归 **47 passed**。已有 fork/get_frames 弃用警告不影响通过。

### 运行记录与限制

- 数据/模型批次：`2a100:/inno/datasets/evaluation/tartanair2_gt/20261206-r1`；最终分析：`analyses/20261206-gt-r2`。`20261206-gt-r1` 是已标记 INCOMPLETE 的中断分析，不作最终结果。
- 缓存预热后重复：A 69.67s、B 33.49s。最初两次重复启动因一次性调度脚本 cwd 错误而找不到 scripts 模块，未加载模型；原失败回执留在 `cached-process-repeat-startup-failed`。修正 cwd 后同配置各重跑一次成功，不将启动失败记为模型 OOM 或质量失败。
- A 的 [UniDepthV2](https://arxiv.org/pdf/2502.20110) / [VDA 补充资料](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Chen_Video_Depth_Anything_CVPR_2025_supplemental.pdf)包含 TartanAir，[Pi4](https://arxiv.org/html/2611.23144v1) 包含 TartanAir V2；具体轨迹重合未知。这是所选数据的真值精度验证，**不是未见数据的零样本泛化证明**，也未证明真实 FPV 或闭环训练收益。
- 已核验全部归档的成员清单、配对、位姿文本和 SHA256；完整 PNG 解码/CRC 验证覆盖本轮选定的 1960 帧，没有声称解码全部未选中的 13824 帧。
- 代码保留于隔离工作树，未 commit、push 或合并。

[完整指标与配对区间](../../ZeroFoundry-phase1-evaluation/datasets/evaluation/tartanair2_gt/20261206-r1/analyses/20261206-gt-r2/reports/comparison.md) · [逐片段及逐窗口 JSON](../../ZeroFoundry-phase1-evaluation/datasets/evaluation/tartanair2_gt/20261206-r1/analyses/20261206-gt-r2/reports/per_clip.json) · [文件核验](../../ZeroFoundry-phase1-evaluation/datasets/evaluation/tartanair2_gt/20261206-r1/analyses/20261206-gt-r2/reports/verification.json)

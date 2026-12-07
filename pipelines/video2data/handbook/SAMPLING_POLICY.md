# 视频和轨迹取样修正

## 先改掉的问题

旧 AU-AIR 每组取 16 张标注图，TartanAir 每组取 32 张图，统一按 10 FPS 播放，造成 1.6 / 3.2 秒短片。这样的数量不能说明连续运动处理有效。两组旧结果保留，但从当前主展示移出，不再继续下载图片凑视频。

当前主展示使用 SpatialVID 原视频、内部生成原视频，以及通过运行验收后加入的 Sekai 游戏航拍视频。人工复核状态与训练准入不变。

## Pi3X 短视频

- 新批次使用 `dense_v1`。默认最多 128 帧，视频在 128 帧以内时逐帧估计；39 帧输入得到 39 个估计点，124 帧输入得到 124 个估计点。
- 超过预算时均匀覆盖整个分析范围，保留首尾。例如 192 帧取 128 帧，不再每十帧才取一帧。
- 不插值补出假的模型结果。返回清单记录原帧号、选取数量、最大帧间隔、是否逐帧、实际推理耗时。
- 模型参数进入 checkpoint 身份。旧配置和结果不覆盖；采样变化创建新 Run 和发布版本。模型返回的采样策略与请求不一致时明确失败。
- 参数越密不代表估计一定正确，轨迹仍是估计相机运动，待人工检查。

算子：`video2data/deploy/models/pi3x_worker.py`；适配：`video2data/tasks/alignment/camera_pose_estimate/pi3.py`。新批次入口仍是 `pipelines/video2data/scripts/pipeline/run_batch.sh prepare/run --plan ...`，原有单步入口保持不变。

## 数据集怎么取

| 来源 | 接入方式 | 时间与切分依据 | 当前状态 |
|---|---|---|---|
| SpatialVID | 原视频及配套轨迹 | 源视频 PTS；预处理找镜头候选，标注后导出片段 | 沿用已发布结果 |
| 内部生成视频 | 原 MP4 和生成记录 | 源视频 PTS；Pi3X 改为密集估计 | 本次另建批次重跑 |
| Sekai Game Drone | 官方连续 MP4、原 Caption 和相机文件 | 保留官方约 10 秒片段；AdaptiveDetector 查突变，关闭会误切暗树林的淡入淡出阈值 | 小样本实跑；相机文件保留，展示轨迹由 Pi3X 估计 |
| AU-AIR | 后续接原始录像，标注图单独作图像数据 | 标注图来自抽帧，不能直接假设连续帧率 | 图片拼视频入口停止，等待原视频接入 |
| TartanAir V2 | 同一环境、轨迹、相机的一整段连续 RGB 序列 | 官方 RGB 10 Hz；原帧号缺口断开，不跨轨迹拼接 | 默认暂停；连续序列准备器已修改，尚未新下载或运行 |

TartanAir 接入不再每 32 帧截一段。显式启用后，一条连续轨迹作为输入；不足 150 帧（15 秒）的零碎段跳过，缺帧时另起连续段。整个来源序列交给后续场景检测处理，分析时长可按数据集配置。预算不足时停下来报告，不能截断后冒充完整序列。

TartanAir 原生 Pose 的统一导入还没接好，因此本轮不声称它已经按完整多模态轨迹验收。AU-AIR 不再提供图片拼视频兜底。

```bash
# 当前只准备原视频，按已有清单运行，不扩大图片下载。
bash pipelines/video2data/scripts/pipeline/run_batch.sh prepare --plan /path/to/new-plan.json
bash pipelines/video2data/scripts/pipeline/run_batch.sh run --plan /path/to/new-plan.json

# 以后明确启用 TartanAir 原生连续序列时使用新目录。
bash pipelines/video2data/scripts/pipeline/prepare_samples.sh tartanair --allow-native-sequence \
  --root /path/to/new-native-sequences --count 2 --environments CoalMine
```

计划中每组可用 `parameters` 调整已有分析参数，例如 `max_seconds: 30`。默认 `adaptive_fade` 同时检测突变和暗场；低照连续镜头可能触发暗场误报，Sekai 的实测配方改为 `scene_detector: adaptive`。时长只限制分析范围，不是动作边界。事件切分没有实施。

`pi3_sampling.max_frames` 可显式调整为 2–256，默认 128；增加预算前先验证显存和耗时，不在失败后悄悄降低分辨率。

## 页面与历史版本

`serve_collection.sh --plan ... --port ... --hidden-datasets auair,tartanair` 从当前选择列表移出旧图片批次。旧链接仍可读，但显示历史提示，不把它们计入当前展示数量。前端只读发布记录，不修改原始视频或人工复核状态。

参考：[TartanAir 官方模态说明](https://tartanair.org/modalities.html)、[AU-AIR 原论文](https://arxiv.org/html/2001.11737)。

## 2026-10-26 密集轨迹实跑

50 条内部原视频已另存发布：18 条 124 帧视频逐帧估计，32 条 39 帧视频逐帧估计。轨迹阶段 334.819 秒；另跑 3 条讲解样例，轨迹阶段 152.008 秒，最长分析范围按 128 帧预算取样。

两组都完成了新 Caption、切分、发布及 10 个阶段的血缘回查，待补发事件为 0。这里通过的是运行与文件结构验收，人工复核和训练准入仍未完成。

- 内部视频发布版本：`review_91640822ecd7357faeb72af29c17ff9c`
- 讲解样例发布版本：`review_ce1686b9afb3cbdc1c036f7325175dd1`
- 轨迹模型峰值 PyTorch 分配：内部组 20.197 GiB、讲解组 20.448 GiB；这是模型记录的分配峰值，不是整台机器总显存。
- CPU 全目录回归：613 通过、2 跳过；4 项旧测试失败已在修改前代码复现（三项依赖旧外部数据路径，一项旧模块名称断言）。本次新增取样/来源/历史路由测试单独通过。

# 矿下点云处理与血缘系统使用教程

适用环境：2026 年 10 月 13 日部署在新 H20 上的版本。

这套系统已经能把一份真实 ROS bag 样例处理成 BEV 检查产物，并记录“用了哪个文件、执行了什么处理、产生了哪些结果”。你可以从网页上的一帧图片，查回原始 bag、对应消息、时间戳、处理参数和代码版本。

第一次使用，先跟着第一至第五部分看一遍，不需要重新部署，也不需要运行任何任务。第七部分才是自己动手运行的练习，会创建新的记录。

## 一 先明确现在已经做到了什么

当前跑通的是这条链路：

```text
已有 ZIP 中的 ROS bag
    ↓ 登记文件、计算哈希、检查容器和 Topic
    ↓ 抽取点云，检查字段和时间戳
    ↓ Ray 调度两个 CPU 分块，生成 BEV
数值数组 + 48 张 PNG + 预览视频 + 逐帧来源映射
    ↓ 固定文件清单，核验文件和血缘记录
网页查看产物，Marquez 查看来源关系和运行历史
```

当前示例的批次名是 `mine-0125-delivery-20261013`，运行编号是：

```text
257ccd9d-b75e-43c2-ad12-eecda590154a
```

本教程后面都用这次运行作例子。编号不用背，复制即可。

这次运行生成了 48 帧，分成两个分块，每块 24 帧。发布清单列出了 60 个文件；处理、发布和血缘核查都已通过。

但它还不是可以直接交给模型训练的数据集：

- 当前只有点云的 BEV 检查视图，没有相机 RGB 视频和点云的精确同步。
- 没有完成机体坐标转换、单位确认、点云去畸变和因果性检查。
- 没有任务切分、指令标注、动作标注和模型训练。
- 没有接公司 NAS 的在线回流，也没有接 TOS。现在读的是 H20 `/diff` 上已有的样例副本。
- 这套部署使用 PostgreSQL 保存 Marquez 的记录，没有使用 seekdb。

所以你会同时看到“处理成功”和 `training_eligible=false`。两者不矛盾：**数据成功处理出来，不等于已经符合训练要求。**

## 二 先分清两个网页和各个组件

### 1 两个网页分别看什么

| 入口 | 作用 | 什么时候看 |
|---|---|---|
| [产物检查页](http://127.0.0.1:8097/) | 播放 BEV 预览、查看当前帧、原始消息和时间戳 | 想知道“实际生成了什么、这一帧来自哪里” |
| [Marquez 血缘页](http://127.0.0.1:13000/) | 查看输入集合、处理作业、输出集合和历史运行 | 想知道“谁处理了谁、是哪一次运行产生的” |
| [Marquez API](http://127.0.0.1:15000/api/v1/namespaces) | 返回机器可读的 JSON 记录 | 排查问题、精确核对某次运行 |

这些 `127.0.0.1` 地址通过 SSH 隧道访问 H20，不是公开网址。你现在能打开就直接用，不必再建一条隧道。换电脑后如何访问，见第六部分。

### 2 真正处理数据的链路和记录血缘的链路不是一回事

```text
处理链路
bag → 点云检查 → BEV 算子 → 数组、图片、视频和清单 → /diff 保存
                    │
                    └─ 运行过程中产生事件
                              ↓
记录链路
                      持久化 outbox
                              ↓ OpenLineage 格式
                        Marquez API
                              ↓
                         PostgreSQL
                              ↓
                         Marquez 网页
```

可以把算子理解成加工机器，把血缘记录理解成生产记录。生产记录告诉你原料和成品的关系，但记录本身不负责加工。

| 名称 | 在这套系统里负责什么 | 不负责什么 |
|---|---|---|
| Task / 算子 | 做一件具体事，例如检查 bag 或投影点云 | 不直接管理数据库 |
| Workflow / 工作流 | 按顺序调用算子，组织一次完整处理 | 不是血缘数据库 |
| Ray | 把两个分块分配给 CPU 工作进程执行 | 不保存长期数据目录，不代替 Marquez |
| OpenLineage | 规定运行事件怎么表达，包括输入、输出、作业和运行编号 | 本身不是数据库，也不渲染点云 |
| Marquez | 接收事件，提供查询和血缘页面 | 不保存 bag、MP4 的文件内容，不自动执行算子 |
| PostgreSQL | 保存 Marquez 的元数据和关联记录 | 不存放这次的点云数组和视频大文件 |
| `/diff` | 保存样例副本、处理结果、清单和恢复文件 | 不是当前 Mac 的磁盘路径 |
| Nginx | 提供 Marquez 官方网页文件并转发网页 API 请求 | 不参与业务数据处理 |

这轮虽然部署在 H20 机器上，算子只申请 CPU，没有申请 GPU。

### 3 页面里的名词怎么理解

| 名词 | 通俗解释 | 当前例子 |
|---|---|---|
| Asset | 一份具体文件的登记记录 | ZIP 是一个 Asset，解压后的 bag 是另一个 |
| Asset ID | 文件在系统中的身份编号 | 当前用文件内容的 SHA-256 生成 |
| source_uri | 文件存放在哪里 | `file:///diff/.../mine_0125.bag.zip` |
| SHA-256 | 根据文件内容计算的校验值 | 文件内容变了，通常校验值也会变；用来检查复制是否完整、原件是否变化 |
| Episode | 一组关联数据的组织单位 | 当前只把这一份 bag 组织成一个检查样例；不代表已完成多 bag 飞行归组 |
| Dataset | 血缘图中的输入或输出数据集合 | `source_...` 是输入集合，`review_...` 是本次结果集合 |
| Namespace | 给一组记录起的分类空间 | `wfzf_mine_review_v1` |
| Job | “执行什么工作”的定义 | `mine_rosbag_to_review`，即矿下 bag 转检查产物 |
| Run | Job 的某一次执行 | `257ccd9d-...`；同一个 Job 可以执行很多次 |
| Manifest | 清单，记录文件、关联、参数或版本 | `dataset_manifest.json` 列出本次发布的文件和哈希 |
| Facet | 附在血缘对象上的补充信息 | 处理参数摘要、代码摘要、Manifest 地址等 |
| Checkpoint | 已完成部分的恢复记录 | 第一块已经完成，恢复时校验后可以不重算 |
| Outbox | 待发送事件的持久化队列 | Marquez 暂时连不上，事件先保存在这里 |

路径和身份不是一回事。文件改了位置，不应因此丢掉原来的身份；但原路径失效后，仍需要维护新的位置映射。**稳定 ID 不会自动修复失效路径。** 当前 PoC 保存的是已登记的固定路径，还没有建设全局位置管理服务。

## 三 从你当前的 Marquez 页面开始看

### 第一步 看懂当前输入数据页面

你现在打开的是以 `source_51804094...` 开头的数据集。它代表本次输入 ZIP 的登记集合，不是视频播放器，也不是 bag 文件浏览器。

右侧抽屉中这些信息容易让人误解：

| 页面显示 | 实际意思 |
|---|---|
| `DATASET TYPE: DB_TABLE` | 当前 Marquez 记录返回的类型标签；并不是已经把点云文件导入关系表 |
| `FIELDS: 0 columns`、`No Fields` | 没有上报表字段 Schema，不是 bag 里没有点云 |
| `QUALITY: N/A` | 没有在这里接入 Marquez 的质量指标展示，不等于质量合格或不合格 |
| `FACETS: {}` | 当前输入集合没有附带自定义 Facet；源文件的细节在 Asset Manifest 中 |
| `VERSION HISTORY` | 这个 Dataset 的版本历史，不是作业的运行历史 |

本轮做的是集合级血缘，不是点云 x、y、z 的列级血缘。因此不要为了消除 `No Fields` 而手工补不存在的字段，也不用点击 `DELETE`。

![当前输入集合详情。No Fields 表示没有登记表字段，不表示没有数据。](tutorial_assets/source_dataset.png)

### 第二步 打开整条处理关系

直接打开 [矿下 bag 处理作业关系图](http://127.0.0.1:13000/lineage/job/wfzf_mine_review_v1/mine_rosbag_to_review?depth=1)。

如果右侧详情挡住了图，点击抽屉右上角的 `×`。图中可以看到：

```text
source_51804094... → mine_rosbag_to_review → review_257ccd9d...
      输入集合             处理作业              输出集合
```

这里的箭头表示：中间这个作业读取左边的数据，产生右边的数据。

名字很长，是因为输入集合用文件哈希标识，输出集合用运行编号标识。网页会截断显示，但不是编号丢失。

![实际部署的 Marquez 关系图。](tutorial_assets/marquez_graph.png)

### 第三步 点击中间的 Job

点击图中间的 `mine_rosbag_to_r...` 节点，而不是页面顶部的标题。右侧会出现作业详情。

先看：

1. 作业名是否为 `mine_rosbag_to_review`。
2. `LATEST RUN` 对应的运行编号是否是本教程示例。
3. 状态是否是 `COMPLETED`。
4. `FACETS` 中的 `drone_execution`，是否带有批次名、代码摘要和 Manifest 地址。

`COMPLETED` 表示 Marquez 收到了成功结束事件，不代表模型训练验收通过。要确认处理产物完整、血缘回查成功，还要看检查页和独立验证记录。

网页上的 `LAST RUNTIME` 是 Marquez 记录的时间范围，不应直接当作整条产线的端到端耗时。当前资源报告还记录了处理过程的 `elapsed_seconds`，两者统计范围不同；严格性能评测需要另外约定起止点。

### 第四步 点击输出 Dataset

点击右边 `review_257ccd9d...`，查看它的 Facet 或版本信息。重点是：

- `manifest_uri`：这份产物清单在哪里。
- `manifest_sha256`：清单的内容摘要，用于核对有没有变化。
- `purpose=review`：当前仅用于检查。
- `training_eligible=false`：不能直接进入训练。

如果看到 `file:///diff/...`，这是服务器路径。直接在 Mac 上打开通常会失败，因为 Mac 上没有这个目录。查看内容应走检查页的文件链接，或者登录服务器。

### 第五步 查看历史运行

回到中间 Job，点击 `RUN HISTORY`，可以看到同一作业过去的执行记录。

当前检查页列出了 13 份已发布记录，其中包含串行、并行、恢复和断连等测试。这不是 13 份独立采集数据，而是同一份样例的多次执行。

注意两个“历史”的区别：

- `RUN HISTORY`：这个 Job 执行了哪些次。
- `VERSION HISTORY`：这个 Dataset 出现过哪些版本。

Marquez 默认关系图反映作业的最新关系。选择旧运行时，不要拿最新图中的输出节点判断旧产物是否还在。准确查旧记录，要根据 Run ID 查询它的输入、输出版本；检查页提供了“所选 Run 血缘记录”入口。

## 四 打开检查页 看实际生成了什么

### 第一步 选择本次示例

打开 [产物检查页](http://127.0.0.1:8097/)，在“运行记录”中选择：

```text
mine-0125-delivery-20261013 · 257ccd9d-b75e-43c2-ad12-eecda590154a
```

预计看到：

```text
处理：succeeded；发布：published；血缘：verified；训练准入：否
```

四个状态分开看：

| 状态 | 回答的问题 |
|---|---|
| 处理成功 | 算子是否执行完成 |
| 发布完成 | 结果是否按固定清单生成并发布 |
| 血缘已验证 | 指定运行和对应产物关系能否从 Marquez 查回 |
| 训练准入为否 | 是否满足训练要求；这一版仍未满足 |

### 第二步 播放或拖动帧滑块

左边是 BEV 预览视频，右边是当前帧 PNG。下面的“输出帧”滑块从 `0` 到 `47`，共 48 帧。

1. 点击左边播放键，右边图片和下面的来源信息会随之变化。
2. 拖动“输出帧”滑块，视频会跳到对应帧。
3. 停在某一帧，查看下面的 Topic、消息序号、时间戳和源文件。

两者能联动，是因为这段 MP4 就由同一批 BEV 图片生成，帧序号是确定的。**这不能证明外部相机 MP4 与 ROS bag 已经同步。**

![检查页。左侧预览和右侧图片按同一输出帧序号联动，下面显示原始消息信息。](tutorial_assets/review_page.png)

### 第三步 别把预览播放时间当成采集时间

当前设置是：

- 点云 Topic 内每 10 条消息抽 1 条，最多取 48 条。
- 48 张图片按固定 10 FPS 编成 MP4，因此视频时长约 4.8 秒。
- 第 0 帧到第 47 帧的 bag record 时间实际相差约 47.002 秒。

因此，预览播放到 2.2 秒，只代表显示到输出帧 22，不代表原始飞行只过去了 2.2 秒。真实时间关系看 `record_ns` 和 `header_ns`。

另外，这里的灰度亮度表达的是经过对数压缩和单帧归一化的网格点数，不是距离，也不是传感器反射强度。不能从 MP4 的灰度值反推出米制深度。

### 第四步 看页面顶部的五个入口

| 入口 | 怎么用 |
|---|---|
| Marquez 最新关系图 | 看这个作业最近一次的输入输出关系 |
| 所选 Run 血缘记录 | 查当前下拉框选中运行的精确记录，尤其适合查历史运行 |
| 数据清单 | 看本次有哪些文件、文件大小、哈希、参数和用途 |
| 逐帧映射 | 每行对应一张输出图片，记录它来自哪条消息 |
| 独立验证记录 | 看文件核查与血缘核查是否通过，以及上次检查时间 |

“独立验证记录”是上次核查留下的结果，不是持续实时监控。若此后文件或服务发生变化，需要重新执行 `verify`。

## 五 用第 22 帧完整走一次回查

这一步是整个系统最值得亲手做的部分。

### 第一步 找到输出帧

在检查页选中本教程的运行，将“输出帧”拖到 `22 / 47`。编号从 0 开始，所以这是第 23 张图片。

对应文件是 `frames/frame_0022.png`。你也可以直接打开 [这一帧图片](http://127.0.0.1:8097/published/257ccd9d-b75e-43c2-ad12-eecda590154a/frames/frame_0022.png)。

### 第二步 看它来自哪条 ROS 消息

页面应显示以下值：

| 字段 | 本次实际值 | 意思 |
|---|---|---|
| 输出帧 | `22` | 产物中的帧序号 |
| ROS Topic | `/cloud_registered_no_point_filter` | 原始点云所在的消息通道 |
| Topic 内消息序号 | `220` | 该 Topic 中按读取顺序从 0 开始编号的消息；不是 bag 全局序号，也不是 `header.seq` |
| record 时间戳 | `1769159349420561152` | bag 记录这条消息的时间，单位纳秒 |
| header 时间戳 | `1769159349393095493` | 消息头声明的时间，具体时钟含义仍以采集端为准 |
| 坐标系 | `world` | 消息里填写的 `frame_id`，不代表轴向和单位已经确认 |
| 有效点数 | `16448` | XYZ 均为有限值的点数 |
| 范围内点数 | `16313` | 落在当前 BEV 投影范围内的点数 |

这里 `220 = 22 × 10`，对应当前每 10 条消息抽 1 条的配置。其他配置不能照抄这个关系，应以映射文件为准。

这条消息的 record 与 header 相差约 27.47 毫秒。它只是两个记录时间的差值，不能直接当成传感器真实延迟，更不能据此推断相机同步误差。

### 第三步 从 Asset ID 查回原文件

该帧对应的 bag Asset ID 为：

```text
asset_53f60098973e84dff19b84ec374398ab2c47b628cc1e9b0457d426c1976ab725
```

打开 [Asset 清单](http://127.0.0.1:8097/published/257ccd9d-b75e-43c2-ad12-eecda590154a/asset_manifest.json)，查找这个 ID，可以看到：

- `source_uri`：解压后 bag 的实际路径。
- `sha256`、`size`：它的内容校验值和大小。
- `extracted_from`：它来自哪个 ZIP Asset。

继续查 `extracted_from`，就会找到：

```text
file:///diff/workspace/miles-drone-lineage-inputs/mine_0125.bag.zip
```

ZIP 内容哈希为：

```text
51804094b7226d313fa9c810e41d385c7f569422f901f90d1329f86ee7150889
```

ZIP 和 bag 哈希不同是正常的：一个是压缩容器，一个是解压后的文件。当前 ZIP 内部文件名存在历史编码问题，清单保留了实际路径；查文件优先用 Asset ID 和清单，不要自行重命名后继续用旧记录。

当前能追到的原件是 H20 上这份已校验副本。公司 NAS 更早的采集目录、设备和飞行任务来源，还没有自动纳入这一轮链路，不能把它说成“采集到训练全链路都已完成”。

### 第四步 查这帧是怎么加工的

打开 [几何说明](http://127.0.0.1:8097/published/257ccd9d-b75e-43c2-ad12-eecda590154a/geometry.json) 和 [运行报告](http://127.0.0.1:8097/published/257ccd9d-b75e-43c2-ad12-eecda590154a/run_report.json)。

当前主要参数如下：

| 参数 | 值 | 含义 |
|---|---|---|
| `operator` | `bev_statistical_projection` | 将点云投影到网格，统计点数和高度范围 |
| `operator_version` | `1.0.0` | 算子声明的版本 |
| `grid` | `256` | 横纵各 256 个格子 |
| `span_native_units` | `40` | 横纵覆盖 40 个原始坐标单位；单位未确认，不能直接写 40 米 |
| `center_xy` | `[0.3829291761, -0.0495450199]` | 从首个抽样点云确定，两个分块共用同一投影中心 |
| `stride` | `10` | 每 10 条点云消息抽一条 |
| `chunk_size` | `24` | 每块最多处理 24 帧 |
| `preview_fps` | `10` | 仅控制预览 MP4 的播放速度 |

代码摘要为：

```text
0fcb666ee2d6ea45c41465ebd03d71d003ba579f8c17f6e0a693fad62a337e74
```

本次还保留了 `code_bundle.zip` 和 `code_manifest.json`。算子版本是人定义的版本号，代码摘要是实际归档代码的校验值；两者都保留，避免“版本名相同但代码改过”无法追查。

### 第五步 确认 Marquez 也能查到这次运行

点击 [所选 Run 血缘记录](http://127.0.0.1:15000/api/v1/jobs/runs/257ccd9d-b75e-43c2-ad12-eecda590154a)，核对：

1. `id` 是本次 UUID。
2. `state` 是 `COMPLETED`。
3. `inputDatasetVersions` 指向 `source_51804094...`。
4. `outputDatasetVersions` 指向 `review_257ccd9d...`。
5. `facets.drone_execution.manifest_uri` 指向本次发布目录。

再看“独立验证记录”中的 `files.passed`、`lineage.passed` 和最外层 `passed`，当前都应为 `true`。

走完之后，你实际查清的是：

```text
第 22 帧 PNG
  → frame_mapping.jsonl 第 22 号记录
  → 点云 Topic 内第 220 号消息及两个时间戳
  → bag Asset 及内容哈希
  → ZIP Asset 及服务器原始副本
  → 本次 Run 的参数、代码摘要和产物清单
  → Marquez 中的对应输入输出版本
```

这才是“能追溯”的具体含义，而不只是图上有三个节点。

## 六 换电脑或关闭终端后 如何重新打开

### 第一步 在 Mac 建立访问隧道

如果网页已经能打开，跳过这一步，避免端口冲突。否则打开 Mac“终端”，执行：

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:13000:127.0.0.1:13000 \
  -L 127.0.0.1:15000:127.0.0.1:15000 \
  -L 127.0.0.1:8097:127.0.0.1:8097 h20-lineage
```

若提示密码，按正常 SSH 登录方式输入；输入时没有字符回显是正常的。认证成功后终端没有新输出、一直停在那里，也正常，说明它在维持通道。

保持这个终端开着，然后在浏览器打开 `http://127.0.0.1:8097/` 和 `http://127.0.0.1:13000/`。

按 `Ctrl+C` 会关闭这条隧道，但不会停止 H20 上的 Marquez 和检查服务。Mac 休眠或网络切换后可能需要重连。

### 第二步 新电脑没有别名怎么办

`h20-lineage` 是当前电脑配置的 SSH 别名，指向 `ubuntu@1.13.198.68`。如果新电脑没有这个别名，将上一条命令最后的 `h20-lineage` 换成：

```text
ubuntu@1.13.198.68
```

首次连接要核对服务器主机指纹。若出现主机密钥变化警告，先找管理员确认，不要直接清空 `known_hosts` 或关闭验证。

同事不能直接访问你发去的 `127.0.0.1` 链接，因为那会指向同事自己的电脑。他需要自己的授权 SSH 通道，或者后续另行部署受控共享入口。当前没有开放公网管理端口。

## 七 自己运行一次最小流程

下面是可选练习，会生成一份新产物和新的血缘记录。只想看已有结果，可以不做。

### 第一步 登录 H20

另开一个 Mac 终端，不要关闭维持网页访问的隧道终端：

```bash
ssh h20-lineage
```

登录后执行：

```bash
cd /home/ubuntu/miles-drone-lineage-repro
pwd
```

应显示 `/home/ubuntu/miles-drone-lineage-repro`。后面的处理命令都在这个服务器终端执行，不是在 Mac 本地执行。

### 第二步 检查服务是否在运行

```bash
docker compose --env-file state/compose.env \
  -f drone_pipeline/deploy/compose.yaml ps
systemctl --user is-active drone-lineage-drone_pipeline.publication
```

预计看到 `db`、`api`、`web` 为 `Up`，检查服务为 `active`。不要把 `state/compose.env` 内容截图或发给别人，里面有数据库凭据。

如果服务没起来，先看第九部分排错，不要一上来重新安装。

### 第三步 检查输入

```bash
venv/bin/python -m drone_pipeline.cli inspect \
  --config drone_pipeline/configs/h20_review.yaml
```

它会检查输入文件哈希、ZIP 和 bag 容器、Topic、消息数量及时间范围。输入 ZIP 不会被修改；若解压缓存不存在，会在独立缓存目录解压，所以“原件只读”不等于整个命令完全不写文件。

检查输出重点看 `episode_id`、`acquisition_info`、`asset_manifest` 和 `usage_eligibility`。此时即使 `is_valid=true`，也只代表通过当前检查用途的门禁，训练用途仍是 blocked。

容器检查会遍历消息记录；当前点云算子只解码选定的标准 PointCloud2 消息，不代表 bag 中所有自定义控制消息的含义已经验证。

### 第四步 发起新运行

```bash
venv/bin/python -m drone_pipeline.cli run \
  --config drone_pipeline/configs/h20_review.yaml \
  --batch-id mine-0125-my-first-run
```

开始时会打印本次 `run_id` 和 `run_dir`，复制保存这个新的 UUID。不要把教程里的旧 UUID 当成刚运行的编号。

`batch-id` 是便于阅读的批次标签，UUID 才是这一次执行的唯一身份。同一批次名再次运行也会创建新 Run，不会自动等同于续跑。

程序随后完成登记、点云准备、两个分块、合并发布和事件交付。这个检查配置不申请 GPU，也不会改旧的发布目录。

### 第五步 看最终状态

成功时应包含：

```text
processing_status: succeeded
publication_status: published
lineage_status: verified
poc_success: true
training_eligible: false
```

不同命令返回的 JSON 结构略有差异，完整状态保存在本次 `runs/<UUID>/state.json`。如果血缘仍为 pending，先保留结果，按第八部分补发事件，不要马上重跑渲染。

### 第六步 重新做独立验证

将下面的 `替换为本次UUID` 换成刚打印的编号：

```bash
venv/bin/python -m drone_pipeline.cli verify \
  --config drone_pipeline/configs/h20_review.yaml \
  --run-id 替换为本次UUID
```

这会重新读源文件和产物，核对哈希、数组、视频、逐帧映射，以及 Marquez 中指定运行和版本的关系。它不重新渲染，但会更新本次验证报告；读文件和计算哈希可能需要一些时间。

结果最外层 `passed=true` 才表示这次独立核查通过。退出码 `0` 表示命令成功，`1` 表示输入或执行错误，`2` 表示验证未通过或 PoC 尚未完成。`inspect` 的命令成功不等于整个 PoC 成功。

### 第七步 回到网页检查

刷新产物检查页，在下拉框选择 `mine-0125-my-first-run`。重复一次“选帧 → 查消息 → 查 Asset → 查 Run”的过程。

Marquez 最新关系图的输出也会变成新的 `review_<UUID>`。旧运行及其产物仍保留。

## 八 任务中断时 该续跑还是重新跑

先区分“加工没完成”和“记录没送出去”。这决定了该做什么。

| 情况 | 正确操作 | 原因 |
|---|---|---|
| 数据已处理和发布，但血缘 pending | `replay-lineage` | 只补发事件，不重新渲染 |
| 进程意外退出，运行仍为非终态，输入和配置没变 | 确认旧进程已退出后 `resume` | 校验已有分块，复用完整部分 |
| 已经是 failed 或 cancelled 终态 | 新 `run`，填写 `--parent-run-id` | 保留失败事实，用新编号记录重试 |
| 修改了输入、处理参数或代码 | 新 `run` | 不能把旧结果当成新配置的结果 |
| 原文件哈希不符 | 停止，核查原件和复制过程 | 不能修改期望哈希来绕过校验 |

### 1 只补发血缘事件

在服务恢复可达后执行：

```bash
venv/bin/python -m drone_pipeline.cli replay-lineage \
  --config drone_pipeline/configs/h20_review.yaml \
  --run-id 替换为需要补发的UUID
```

程序读取已经落盘的原事件，继续发送并重新验证。完成后看 `delivery.pending` 是否为 `0`，以及 `passed` 是否为 `true`。它不会重新生成 BEV。

### 2 恢复未结束的运行

```bash
venv/bin/python -m drone_pipeline.cli resume \
  --config drone_pipeline/configs/h20_review.yaml \
  --run-id 替换为中断运行的UUID
```

不是“目录里有文件就跳过”，而是核对输入、参数、代码及 checkpoint 文件哈希，只有一致且完整的部分才复用。缺失或损坏分块重新计算。

不要在同一任务还在正常运行时手工启动恢复；也不要为了恢复旧任务，把已经改过的代码冒充旧版本。

### 3 失败后创建新运行

```bash
venv/bin/python -m drone_pipeline.cli run \
  --config drone_pipeline/configs/h20_review.yaml \
  --batch-id mine-0125-retry \
  --parent-run-id 替换为失败运行的UUID
```

新的执行有新的 UUID，并在运行报告中关联旧 Run。这个关联不等同于 Marquez 页面上的 `PARENT JOB`；后者描述作业层级，不是本项目的重试来源字段。

日常使用不需要运行故障注入或完整验收脚本。仓库中的真实验收脚本会短暂停止本项目的 API、数据库，用来验证恢复能力，不适合一边向同事演示一边执行。

## 九 常见问题怎么查

### 网页打不开

在 Mac 终端先查两个本机入口：

```bash
curl --fail --max-time 5 http://127.0.0.1:8097/catalog.json
curl --fail --max-time 5 http://127.0.0.1:15000/api/v1/namespaces
```

- 两个都连接失败：先检查 SSH 隧道是否还在，不要先改服务器。
- 8097 能打开，15000 失败：检查 API 转发和 Marquez API 服务。
- 13000 网页能打开，但没有数据：网页和 API 不是同一项服务，继续查 API 是否可用。
- 建隧道时报 `Address already in use`：端口已被使用。先确认是否已有可用隧道，不要直接杀掉占用进程。
- SSH 主机指纹变化：找管理员核实新指纹，不盲目删除旧记录。

### 原始文件路径在 Mac 上打不开

`/diff/...` 是服务器路径，`file:///diff/...` 也一样。请用检查页提供的 HTTP 链接读取产物，或登录 H20 查看。原始 bag 没有通过检查页对外提供整文件下载。

### 页面只有一个节点 或看不全

先关闭右侧抽屉，打开前面给出的 Job 关系图直达链接，检查 Namespace、Name 和 Depth。图被抽屉遮挡、缩放位置改变，与后台缺失记录不是一回事。历史运行则直接查选中 Run 的 API，不能只看最新图。

### 图显示完成 但不放心文件是否完整

运行 `verify`。图里有记录只能证明元数据关系存在，不能单靠图证明磁盘文件仍完整。

### 查看服务日志

以下命令在服务器程序目录执行，都是只读查看：

```bash
docker compose --env-file state/compose.env \
  -f drone_pipeline/deploy/compose.yaml logs --tail 80 api
journalctl --user -u drone-lineage-drone_pipeline.publication -n 80 --no-pager
```

日志中若出现环境配置、内部地址或文件路径，发给外部厂商前先脱敏。不要导出完整容器环境变量。

### 确认服务只是停止后 如何启动

只有在确认本项目服务停止、且不是别人正在维护时，再执行：

```bash
docker compose --env-file state/compose.env \
  -f drone_pipeline/deploy/compose.yaml up -d
systemctl --user start drone-lineage-drone_pipeline.publication
```

当前部署已经初始化，不需要为了“打开网页”重新执行 setup。不要删除数据库目录、执行 `down -v`，或清理旧运行来让图看起来简单。

## 十 文件放在哪里 数组怎么读

### 1 三个位置

| 位置 | 内容 |
|---|---|
| `/home/ubuntu/miles-drone-lineage-repro` | 代码、Python 环境、服务配置 |
| `/home/ubuntu/miles-drone-lineage-repro/state/postgres` | Marquez 数据库，使用服务器本地磁盘 |
| `/diff/workspace/miles-drone-lineage-repro` | 缓存、运行记录、checkpoint 和发布产物 |

原始 ZIP 副本单独放在 `/diff/workspace/miles-drone-lineage-inputs/mine_0125.bag.zip`，不放进产物目录。

### 2 一次运行的主要文件

```text
/diff/workspace/miles-drone-lineage-repro/
├── cache/extracted/                 解压后的缓存
├── runs/<UUID>/
│   ├── config.json                  当次配置快照
│   ├── state.json                   当次处理、发布和血缘状态
│   ├── checkpoint/prepare/          抽样点云与统一投影中心
│   ├── checkpoint/chunk_0000/       第一块结果
│   ├── checkpoint/chunk_0001/       第二块结果
│   ├── events/                      原始运行事件
│   ├── outbox/pending/              待发送事件
│   ├── outbox/sent/                 已发送事件
│   └── reports/verification.json    独立验证报告
└── published/<UUID>/
    ├── asset_manifest.json          ZIP、bag 和原文件关联
    ├── episode_manifest.json        样例及其模态和时间范围
    ├── dataset_manifest.json        固定发布清单与文件哈希
    ├── bev.npz                      数值数组
    ├── frames/                      逐帧 PNG
    ├── preview.mp4                  人工预览
    ├── frame_mapping.jsonl          逐帧消息映射
    ├── geometry.json                投影参数及未确认事项
    ├── quality_report.json          当前检查范围及异常
    ├── resource_report.json         分块、资源及耗时记录
    ├── run_report.json              本次运行参数和版本
    ├── items.jsonl                  处理态样本记录
    └── code_bundle.zip              本次代码归档
```

`runs` 中状态和验证报告可能继续更新；`published` 是固定产物，不应该原地修改。发现问题应修正处理逻辑后发布新 Run，而不是直接修改已经发布的图片或清单。

这里的不可覆盖由当前流程和校验机制保证，不是已经启用了对象存储 WORM 或无法绕过的系统级防篡改。拥有服务器写权限的人仍需遵守目录保护规则。

### 3 读取真实数组

如果要研究模型输入，读取 `bev.npz`，不要把预览 MP4 当作数值真值。下面只读数组并打印形状，不训练模型、不修改文件。

在服务器程序目录执行：

```bash
venv/bin/python - <<'PY'
from pathlib import Path
import numpy as np

run_id = "257ccd9d-b75e-43c2-ad12-eecda590154a"
folder = Path("/diff/workspace/miles-drone-lineage-repro/published") / run_id
with np.load(folder / "bev.npz", allow_pickle=False) as data:
    for key in data.files:
        print(key, data[key].shape, data[key].dtype)
    print("帧 22 有点网格数:", int(data["valid_mask"][22].sum()))
    print("帧 22 record_ns:", int(data["record_ns"][22]))
PY
```

主要通道：

| Key | 内容 | 使用时要注意 |
|---|---|---|
| `count` | 每个格子中的点数，形状 `[48,256,256]` | 点数不等于占据概率 |
| `min_height` | 格子内最小 Z | 原坐标 Z，不是离地高度 |
| `max_height` | 格子内最大 Z | 无点格子为 NaN |
| `valid_mask` | 该格子是否有有效点 | false 不代表确认无障碍 |
| `record_ns` | 每帧原始 bag 记录时间 | int64 纳秒，不能先转普通浮点数再当精确时间使用 |
| `header_ns` | 每帧消息头时间 | 是否与其他传感器同一时钟域仍需确认 |

数值数组按 `[y,x]` 保存，预览图翻转了 Y 方向以便显示。比较数组和 PNG 时要考虑这个显示变换。

## 十一 后面怎么接自己的管线

当前代码已经放在 `data_pipeline_new` 的无人机分支内：

```text
drone_pipeline/tasks/acquisition.py     读取、登记、检查输入
drone_pipeline/tasks/processing.py      解析点云、检查字段、确定抽样和中心
drone_pipeline/tasks/conversion.py      BEV 分块统计和预览图片生成
drone_pipeline/tasks/evaluation.py      独立文件与血缘验证
drone_pipeline/workflows/               工作流、发布、恢复与事件组织
common/lineage/                         OpenLineage 与 outbox
common/storage/                         文件读写、哈希与原子写入
```

业务算子和血缘适配分开：以后换成更好的前向深度投影或 BEV 算子，应让算子返回产物路径、质量结果和错误原因，由工作流统一登记，不要让每个算子自己连接 Marquez 数据库。

接下一份数据，建议仍按小样例推进：

1. 确认新文件传输完成，保存独立只读副本，计算真实哈希。
2. 新建独立配置，不覆盖当前演示配置；更新输入路径和预期哈希。
3. `inspect` 核对 Topic 和时间范围。多个点云 Topic 无法唯一确定时，在配置中明确填写 `topic`。
4. 暂时沿用少量帧和两个 CPU 分块，先确认消息能读、投影合理、来源映射完整。
5. 创建新 Run，保留新产物，执行独立验证。
6. 确认真实坐标、单位、传感器语义和因果性后，再讨论训练准入。

当前配置不是任意大规模数据都能直接套用：源文件只支持本地 ZIP 或 bag；多 bag Episode 归组尚未实现；三个预留阶段 alignment、segmentation、annotation 不能直接设为 true；TOS 地址也会明确报未实现。

未来接 NAS 或 TOS，主要增加文件接入和存储适配，再把外部采集标识与已有 Asset/Episode 关联。血缘中保留的参数、运行和产物关系仍然需要，不会因为换了存储而消失。

## 十二 向同事演示时 按这个顺序

1. 打开检查页，选本教程的运行，说明“这是实际 bag 处理出来的 48 帧检查产物”。
2. 播放预览，拖到帧 22，展示 Topic、消息序号、时间戳和源 Asset。
3. 打开 Asset 清单，找到 bag，再沿 `extracted_from` 查到 ZIP 副本。
4. 打开运行报告，展示参数和代码摘要。
5. 打开 Marquez，展示输入集合、处理作业和输出集合，再看运行历史。
6. 打开独立验证记录，说明文件和血缘都已核查；最后明确“还没有完成训练准入、RGB 同步、NAS 自动回流和 TOS 接入”。

可以这样概括：

> 目前在现有服务器上跑通了一份矿下 bag 的点云处理与血缘最小流程。输出包括数值 BEV、预览视频和逐帧来源映射，能从某一帧查回原始消息、文件、参数和代码版本。中断恢复和血缘补发已做过验证。下一步是在这条链路上接自己的数据处理算子，再逐步补齐采集来源和训练质量门禁。

## 附录 维护入口

- 项目运行与部署说明：[README](README.md)。
- 当前配置：[h20_review.yaml](configs/h20_review.yaml)。
- 命令入口：[cli.py](cli.py)。
- 检查页面实现：[review_server.py](review_server.py)。
- Marquez 服务配置：[compose.yaml](deploy/compose.yaml)。

教程中的页面字段、运行编号和逐帧示例来自本次部署的实际记录。截图为实际网页，不是示意生成图。查看、写教程不会重新运行处理任务；第七、八部分的命令仅供你需要时手动执行。

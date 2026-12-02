# 无人机数据管线：代码架构与扩展指南

沿用张航确认的职责目录与处理顺序，原始方案是架构基线。这里描述当前实现位置与扩展接口；具体模型和交接模块保留其来源与版本，不把规划能力写成已完成。

当前入口、异常筛查分支、页面与历史实验的位置见 [代码框架导读](CURRENT_CODE_FRAMEWORK.md)。本页是完整能力目录，规划项不代表已有实现。

![代码架构与数据流](assets/code-architecture.png)

交互页面：服务启动后打开 `/architecture`；本批真实耗时和切分结果在 `/overview`。视频各阶段独立运行见 [手动处理指南](MANUAL_STAGES.md)，对应页面 `/manual`。

## 1. 结构保持稳定，变化发生在接口处

```mermaid
flowchart TB
    G[Cap3D → Qwen Prompt → MiniMax] -->|generation Manifest| W[workflows：选择处理链路]
    V[已有视频 / SpatialVID] --> W
    W --> A[acquisition 接入]
    A --> P[processing 预处理 / 镜头检测与分析范围划分]
    P --> L[alignment 轨迹与源帧对应]
    L --> N[annotation 内容与指令比对]
    N --> S[segmentation 标注后切分]
    S --> C[conversion 冻结 review]
    C --> E[evaluation 独立回读验收]
    B[ROS bag] --> R[独立 ROS / BEV 分支]
    R --> C
    W -.共享机制.-> K[common：合同 / I-O / 存储 / 血缘 / 模型客户端]
    K --> O[OpenLineage → outbox → Marquez → PG]
    C --> F[文件 / Manifest]
    O --> U[review：复核 / 来源回查]
    F --> U
```

箭头表示视频主线依赖；质量检查贯穿过程，最终独立验收在发布后读取真实文件和血缘。预处理只划定模型要看的范围，不导出视频切片；对齐、标注完成后才生成 Segment。镜头候选不是动作事件，事件切分尚未实现。ROS 分支保留自己的依赖关系。

## 2. 完整代码树

规划路径不代表已有目录或可执行算子。`video_curation` 保留兼容导入；新算法在七类 `tasks` 中实现。

```text
drone-data-pipeline/  # 当前仓库根目录；职责沿用原 data_pipeline 设计
├── common/  【部分实现】公共基础层
│   ├── contracts/  【已实现】输入输出、状态、Schema 验证
│   ├── core/  【已实现】基类与注册表
│   ├── inference/  【部分实现】共享模型、限速重试、请求与耗时记录
│   │   ├── codex_cli.py  【已实现】Codex 独立会话视觉调用与实际模型记录核对
│   │   └── gateway.py  【已实现】共享模型客户端：限速、重试与请求回执
│   ├── io/  【已实现】JSONL 与视频 I/O
│   ├── lineage/  【已实现】事件落盘、补发、回查；新批次可选中文线级身份，旧记录不改
│   ├── storage/  【部分实现】本地已验；对象存储适配待验证
│   └── utils/  【已实现】日志、单调时钟计时与持久化分项
├── drone_pipeline/
│   ├── configs/  【部分实现】配置与数据合同
│   │   ├── workflows/  【已实现】三类工作流模板
│   │   ├── tasks/  【部分实现】模型和参数模板
│   │   │   ├── asset_variations.example.json  【已实现】可替换素材与四类变化的配置模板
│   │   │   ├── background_studio.example.json  【已实现】换景服务与本地目录配置示例
│   │   │   └── civilian_flight_variations.example.json  【已实现】民用地面飞行画面的背景天气参考模板
│   │   └── sources/  【部分实现】来源规范
│   ├── schemas/  【已实现】五类 Manifest Schema
│   ├── framework/  【已实现】统一 CLI 与配置校验
│   ├── nav_generation/  【部分实现】生成子系统
│   │   ├── maas_v2v.py  【已实现】MaaS 视频重绘与 H3 首帧生成适配：任务收据、恢复与下载
│   │   ├── pipeline.py  【已实现】编排、freeze、curate、恢复
│   │   ├── runtime.py  【已实现】MiniMax 服务管理
│   │   ├── vendor/  【已实现】归档：objects / tasks / prompts / motion_profiles / videos / h3_runtime
│   │   └── vendor.py  【已实现】固定源码快照校验与加载
│   ├── workflows/  【部分实现】工作流编排
│   │   ├── generated_video_to_review/  【已实现】生成 → 视频复核
│   │   │   ├── background_studio.py  【已实现】上传视频换景的固定准备流程：原帧裁剪、背景天气模板、冻结输入并复用H3执行器
│   │   │   ├── r2v_quality.py  【已实现】视频重绘或 H3 首帧生成三类对照；按任务 ID 恢复、逐条验收
│   │   │   └── scene_variations.py  【已实现】独立美术素材的多参考图完整成片、单步恢复、成像后处理与独立Caption
│   │   ├── grid_return_to_dataset/  【规划】电网端侧自动回流
│   │   ├── mine_rosbag_to_dataset/  【已实现】ROS bag → BEV 复核
│   │   └── web_video_to_dataset/  【已实现】已有视频 → review 版本
│   │       ├── badcase_specialists.py  【已实现】专项检查的准备、独立启动、并发、恢复、汇总与发布
│   │       ├── batch.py  【已实现】多数据集批次与单阶段进程调度，持久化状态和续跑
│   │       ├── caption_comparison.py  【已实现】Caption模板对照：同视频准备、排队、恢复、原回答与血缘核对
│   │       ├── dense_review.py  【已实现】首轮未定样本逐帧复查；冻结来源、分模型运行、恢复
│   │       ├── feedback_regression.py  【已实现】18条回归与2条诊断编排、冻结、恢复、独立验收
│   │       ├── full_replay.py  【已实现】全数据组重跑：主线、生成专项检查、最终验收；失败组不阻塞其他组
│   │       ├── local_screening.py  【已实现】20/40冻结划分与A/B/C/D编排；人工门槛控制全量
│   │       ├── manual.py  【已实现】单步启动、依赖校验、结果读取；不自动执行上下游
│   │       ├── parallel_prompt_screening.py  【已实现】只调整调度并发；复用冻结的分窗口协议和缓存
│   │       ├── prompt_video_screening.py  【已实现】长Prompt与视频五模型对照：冻结、独立调用、恢复与独立验收
│   │       ├── visual_criteria.py  【已实现】画面指标实验：准备、独立调用、断点恢复、原回答验收
│   │       └── whole_video_screening.py  【已实现】整段盲审后核对Prompt；开发集和全量实验分开启动
│   ├── tasks/
│   │   ├── acquisition/  【部分实现】接入登记
│   │   │   ├── real/
│   │   │   │   ├── edge_return_ingest/  【规划】端侧自动回流
│   │   │   │   └── rosbag_ingest/  【已实现】bag 登记
│   │   │   ├── synthetic/
│   │   │   │   ├── model_video_ingest/  【已实现】视频与生成清单登记
│   │   │   │   │   └── report_import.py  【已实现】内部 H3 报告接入：清单校验、历史初筛留档、按任务交接
│   │   │   │   └── simulator_ingest/  【规划】仿真标准接入
│   │   │   ├── web/
│   │   │   │   └── web_video_ingest/  【规划】统一 web 入口待迁入；当前适配在 multisource
│   │   │   └── web_video_ingest/  【已实现】SpatialVID / TartanAir / AU-AIR / 生成视频的有界取样与原始记录
│   │   ├── processing/  【部分实现】预处理
│   │   │   ├── clean/
│   │   │   │   ├── invalid_frame_remove/  【规划】自动删帧未做；当前只记录异常
│   │   │   │   ├── video_deduplicate/  【已实现】精确重复与近重复候选
│   │   │   │   └── video_denoise/  【规划】视频修复
│   │   │   ├── filter/
│   │   │   │   ├── dense_review_evidence.py  【已实现】原帧逐帧解码、PTS与原件哈希检查、固定区域放大
│   │   │   │   ├── local_evidence.py  【已实现】固定裁剪区域、LK跟踪与局部平面残差
│   │   │   │   ├── media_quality_filter/  【已实现】可读性与画质
│   │   │   │   ├── prompt_video_evidence.py  【已实现】生成输入核验与无人工标签的8fps原帧证据冻结
│   │   │   │   ├── task_relevance_filter/  【规划】预筛入口待做；指令比对现位于 annotation
│   │   │   │   └── temporal_evidence.py  【已实现】覆盖全时间轴的连续原帧分析窗口，不导出切片
│   │   │   ├── prepare_analysis/  【已实现】镜头检测与分析范围划分（不导出切片）
│   │   │   └── standardize/
│   │   │       ├── r2v_reference.py  【已实现】参考视频固定裁剪与 24 fps 标准化；保留源文件哈希
│   │   │       ├── sensor_standardize/  【部分实现】ROS 点云布局检查
│   │   │       ├── video_effect.py  【已实现】游戏美术成片的模糊、压缩、噪声与低分辨率效果；参数和源哈希可回查
│   │   │       └── video_standardize/  【规划】统一标准化待做；切片转码现位于 segmentation
│   │   ├── alignment/  【部分实现】时空对齐
│   │   │   ├── action_align/  【规划】真实动作对齐
│   │   │   ├── camera_pose_estimate/  【部分实现】ViPE / Pi3 / Pi3X；显式源帧映射与尺度声明
│   │   │   ├── multimodal_time_align/  【规划】通用同步待做；视频帧映射现位于 pose_align
│   │   │   └── pose_align/  【已实现】来源轨迹与帧对应
│   │   ├── annotation/  【部分实现】内容标注
│   │   │   ├── action_annotate/  【规划】真实动作标签
│   │   │   ├── safety_event_annotate/  【规划】安全事件真值
│   │   │   ├── task_annotate/  【部分实现】语义冲突规则
│   │   │   └── vlm_caption/  【已实现】完整 Caption、生成画面专项筛选；任务完成度单独保存
│   │   │       ├── background_studio.py  【已实现】换景VLM：Qwen观察原片和结果、DeepSeek改写；请求及失败收据留存
│   │   │       ├── badcase_specialists.py  【已实现】五路独立生成异常检查：出现消失 / 漂移 / 场景突变 / 形变 / 穿模
│   │   │       ├── dense_review.py  【已实现】逐帧观察与证据核对；复查后只给保留或剔除
│   │   │       ├── feedback_criteria.py  【已实现】人标分类与物理画面筛查
│   │   │       ├── feedback_temporal.py  【已实现】同帧提示与连续帧复查协议
│   │   │       ├── lingbot_caption.py  【已实现】同事单段Caption模板适配：真实PTS、完整范围、保留原回答
│   │   │       ├── local_screening.py  【已实现】自动定位与四组独立视觉调用；不传人标答案
│   │   │       ├── prompt_video_screening.py  【已实现】严格Prompt核对与画面检查；统一结构、原文引用与原帧校验
│   │   │       ├── scene_caption.py  【已实现】普通场景及游戏美术成片的独立完整Caption；不读取生成要求
│   │   │       └── visual_criteria.py  【已实现】画面指标复查：实体、相对运动、连续帧抖动；观察事实和生成异常分开
│   │   ├── segmentation/  【部分实现】标注后切分
│   │   │   ├── event_clip/  【规划】事件/任务切分
│   │   │   ├── fixed_clip/  【已实现】fixed / hybrid 最终片段导出
│   │   │   └── scene_clip/  【规划】独立纯镜头模式
│   │   ├── conversion/  【部分实现】转换与发布
│   │   │   ├── dataset_export/  【已实现】冻结 review 版本
│   │   │   │   └── media_bundle.py  【已实现】视频、模型完整 Caption、对应轨迹和来源映射交接清单
│   │   │   ├── logs_to_trajectory/  【规划】通用飞行日志适配
│   │   │   ├── rosbag_to_bev/  【已实现】独立 ROS / BEV 分支
│   │   │   ├── to_hdf5/  【规划】训练格式接入
│   │   │   └── trajectory_normalize/  【规划】通用规范化待做；现位于 alignment 来源适配
│   │   └── evaluation/  【部分实现】评估与验收
│   │       ├── annotation_visualization/  【规划】评估适配入口待做；实际工作台位于 review
│   │       ├── dataset_statistics/  【已实现】本批数量与耗时
│   │       │   ├── assistant_visual.py  【已实现】助手直接视觉复看结果导出：校验360条、保留证据、互斥候选清单，不调用模型
│   │       │   ├── batch_report.py  【已实现】多来源批次统计：实际数量、Caption、镜头边界、耗时和验收状态
│   │       │   ├── feedback_book.py  【已实现】各轮结果分页；首页保留原始人标
│   │       │   ├── feedback_criteria.py  【已实现】分类与物理判断分别汇总
│   │       │   ├── feedback_diagnosis.py  【已实现】原视频、输入帧、原回复与规则诊断对照页
│   │       │   ├── feedback_history.py  【已实现】核对历史模型、样本哈希和判断，补入独立小批结果
│   │       │   ├── feedback_reparse.py  【已实现】原回复独立解析与文件校验，不重新推理
│   │       │   ├── feedback_review.py  【已实现】统一历史结果展示
│   │       │   ├── feedback_scope.py  【已实现】按排除项保留混合人标，逐条核对历史结果与复看证据
│   │       │   ├── human_feedback_comparison.py  【已实现】历史人标对照：排除指令原因，按问题类别统计视频命中与分歧
│   │       │   ├── local_execution_audit.py  【已实现】独立重解码首中尾帧、核对原PTS和服务实例指纹
│   │       │   ├── local_review_export.py  【已实现】仅按人工物理结论冻结可用/剔除/待确认清单，原文件不删除
│   │       │   ├── local_screening.py  【已实现】追加式人工物理标签、分层指标与失效归因
│   │       │   ├── model_experiment.py  【已实现】独立模型筛查对照
│   │       │   ├── prompt_screening_human.py  【已实现】恢复全类人标，核对同源视频和Prompt；按完整处理/共同样本统计一致率、找回与分歧
│   │       │   ├── prompt_video_screening.py  【已实现】候选、待确认与执行失败分开汇总；不自动确认训练准入
│   │       │   ├── r2v_quality.py  【已实现】复用基础画质检查、冻结 generation 交接、独立文件验收
│   │       │   ├── scene_variations.py  【已实现】普通场景阶段回查：修改预览、成片、Caption与来源哈希
│   │       │   ├── screening_comparison.py  【已实现】同批版本对照、规则影响与人工标签指标
│   │       │   ├── verify_dense_review.py  【已实现】复查结果独立验收：原回答、模型、证据与帧覆盖
│   │       │   └── visual_criteria.py  【已实现】全部视频复查，人标排除指令与首帧要求后逐项对照
│   │       ├── manifest_validate/  【已实现】视频/ROS 独立验收
│   │       ├── media_quality/  【规划】独立汇总入口待做；指标现位于 processing/filter
│   │       └── multimodal_consistency/  【部分实现】语义检查接入
│   ├── multisource/  【部分实现】现有多来源适配
│   ├── video_curation/  【部分实现】旧入口兼容；算法已迁出
│   └── publication.py  【已实现】运行层的发布包读取、来源回查与复核记录
├── deploy/  【部分实现】部署与平台接入
│   └── models/  【已实现】Qwen / Pi3 / Pi3X 任务自有服务生命周期
│       └── pi3x_worker.py  【已实现】Pi3X 本地执行；固定源码/权重、输入白名单、真实抽帧、原生尺度
├── wm_pipeline/  【部分实现】旧业务线，未整体重构
├── wam_pipeline/  【部分实现】旧业务线，未整体重构
├── tests/  【部分实现】回归、合同、恢复与架构检查
├── scripts/
│   ├── feedback/
│   │   ├── build_feedback_book.sh  【已实现】多页报告整理入口，不调用模型
│   │   ├── build_feedback_scope.sh  【已实现】排除三类后的同样本对照入口，不重跑推理
│   │   ├── reparse_feedback.sh  【已实现】只读解析修复入口
│   │   ├── run_feedback_regression.sh  【已实现】诊断与回归启动入口
│   │   └── run_feedback_screening.sh  【已实现】独立启动入口
│   ├── generation/
│   │   ├── prepare_asset_variations.py  【已实现】普通美术素材配置与参考帧准备
│   │   ├── prepare_local_reference_pilot.py  【已实现】只读本地参考片与原Prompt，准备小批画面质量对照计划，不继承动作标签
│   │   ├── run_asset_variations.sh  【已实现】美术素材变化的单命令执行、恢复、质检和发布
│   │   └── run_background_studio.sh  【已实现】视频换景操作页启动入口，凭据只在内存
│   └── screening/
│       ├── local_screening_controller.py  【已实现】开发集有限重试；不自动启动360全量
│       ├── model_experiment_controller.py  【已实现】独立批次启动、有限失败重试、刷新与验收
│       └── run_local_screening.sh  【已实现】单步启动与恢复入口
└── web/
    ├── backend/  【部分实现】复核与回查工作台
    │   ├── annotation_comparison.py  【已实现】只读对照：旧新Caption、模型原判断与合并规则分开展示
    │   ├── background_studio.py  【已实现】换景操作服务：本机或同WiFi上传、限额串行队列、任务ID恢复、原片与结果发布
    │   ├── collection.py  【已实现】多个批次的只读结果入口
    │   ├── dense_review.py  【已实现】将既有逐帧复查结果发布为展示数据
    │   ├── presentation.py  【已实现】真实模型、状态与耗时显示；不改冻结标识
    │   ├── prompt_screening_human.py  【已实现】只读发布原人标与当前各模型对照，不改变推理或人工判定
    │   ├── prompt_screening_monitor.py  【已实现】读取既有进程和调用记录，发布实时进度；不启动模型
    │   ├── prompt_screening_results.py  【已实现】导出视频、长Prompt、两轮原回答和证据时间的只读展示副本
    │   ├── publish_prompt_human.py  【已实现】同源视频与 Prompt 校验后发布既有翻译和历史结果
    │   ├── r2v_quality.py  【已实现】参考视频与生成结果并排；参数、耗时、时间点复看
    │   ├── resources.py  【已实现】web 页面与静态资源的统一路径定位
    │   ├── server.py  【已实现】页面、API、媒体与同源复核写入
    │   └── static_server.py  【已实现】只读视频页与按证据时间跳转
    └── frontend/
        ├── assets/
        │   └── prompt_human_models.js  【已实现】历史、实时与逐帧复查结果的页面适配
        └── pages/
            ├── background_studio.html  【已实现】视频上传、参考框、背景天气选项、进度与对照结果
            ├── dense_review.html  【已实现】逐帧复查页面：原视频、可跳转证据和二选一准入
            ├── feedback_review.html  【已实现】复用人标页面
            ├── intermediates.html  【已实现】逐样本执行结果；画质、来源轨迹、模型证据、最终片段与在线逐帧回查
            ├── lineage.html  【已实现】中文执行血缘；按真实输入输出合同绘图
            ├── local_evidence.html  【已实现】原视频、定位、跟踪、原回答、盲看复核
            ├── manual.html  【已实现】手动处理台；阶段状态、结果与独立启动命令（只读，不代启模型）
            ├── prompt_human.html  【已实现】中文生成 Prompt、人标与历史版本逐条阅读
            ├── prompt_screening_human.html  【已实现】人标分类、黄色待确认、新旧共同样本及逐条视频/原回答比较
            ├── prompt_screening_results.html  【已实现】新旧实验分开浏览；模型、任务和状态筛选及原帧定位
            ├── results.html  【已实现】最终结果；视频、Caption、轨迹同步查看与导出（只读）
            └── terra_human.html  【已实现】Terra 混合密度复看专页；消费归档，不启动推理
```

## 3. 模块的输入、算法与输出

### 生成子系统

实现位置：`drone_pipeline/nav_generation`。

- **输入**：Cap3D 物体描述、任务配额、左右方向、seed、模型配置
- **具体处理**：确定性抽样与配额分配 → Qwen 筛物体和写 Prompt → MiniMax FL2VA + 8 步 LoRA；固定交接源码及哈希
- **输出**：视频、任务 ID、实际 Prompt、seed、模型版本、generation_manifest.json
- **扩展方式**：增加生成模型时扩展生成适配器，继续交付同一生成清单；接入层不重复生成。
- **当前边界**：已接入交接代码和恢复机制；已有视频和 SpatialVID 批次不重新生成。任意规模生成、风格扩增和自动反馈再生成未验收。

### 工作流编排

实现位置：`drone_pipeline/workflows`。

- **输入**：来源清单、工作流 profile、运行参数
- **具体处理**：统一入口 → 已注册分支 → 算子调用；支持整条运行或显式单步启动，以校验过的阶段清单交接
- **输出**：按序执行的阶段结果、运行报告和独立血缘 Run
- **扩展方式**：新业务流程在 workflows 增加分支并注册 FAMILIES；复用七类 tasks，算法不堆进编排文件。
- **当前边界**：三类固定工作流入口可用；不是任意 YAML DAG 编辑器。矿下分支按 ROS 依赖执行，不套视频步骤。

### 接入登记

实现位置：`drone_pipeline/tasks/acquisition`。

- **输入**：原文件、来源说明、授权状态、生成或数据集 sidecar
- **具体处理**：SHA-256 校验、只读原件、稳定 Asset / Episode ID；bag 读取 Topic 和时间范围
- **输出**：Asset、Episode、来源快照、登记失败原因
- **扩展方式**：新数据源先转成输入合同，保留来源 ID、路径与哈希，再调用现有工作流。
- **当前边界**：SpatialVID 等来源解析仍在 multisource；没有伪造一个已经统一的 web 接入目录。NAS 自动扫描和仿真标准接入待做。

### 预处理

实现位置：`drone_pipeline/tasks/processing`。

- **输入**：原视频、源 PTS、来源信息
- **具体处理**：FFmpeg 完整解码；OpenCV Laplacian、亮度、帧差；SHA-256 + DCT pHash；ContentDetector(27) 与时间异常边界；可选 AdaptiveDetector（相邻变化相对局部均值）+ ThresholdDetector（淡入淡出），保存边界截图和分数
- **输出**：质量指标、异常区间、重复候选；分析范围的起止帧和时间，不导出切片
- **扩展方式**：清洗规则放 clean / filter，来源标准化放 standardize；阈值进入版本化配置并通过抽查校准。
- **当前边界**：不自动删帧或修复视频。这里只划范围，不导出切片；对齐和标注后才生成 MP4。事件切分还没做。

### 时空对齐

实现位置：`drone_pipeline/tasks/alignment`。

- **输入**：连续帧范围、源 PTS，或来源 Pose / 内参 / 帧索引
- **具体处理**：可选 ViPE、Pi3 Demo 或任务专用 Pi3X 服务；SpatialVID 源 w2c 转 c2w；检查有限值、旋转矩阵、数量和帧映射
- **输出**：估计相机位姿、内参或明确空值、源帧号、PTS、模型与尺度声明
- **扩展方式**：新增轨迹后端放 camera_pose_estimate，保持同一帧映射合同；缺失帧不静默截断或外推。
- **当前边界**：Pi3 / ViPE 已实跑；Pi3X 已取得矿洞演示视频真实位姿，小批完整验收见批次报告。不是视频—ROS 精确同步，不提供真实控制量或米制速度。

### 内容标注

实现位置：`drone_pipeline/tasks/annotation`。

- **输入**：源视频确定性抽帧、参考指令、有效轨迹摘要
- **具体处理**：本地 Qwen 或共享 DeepSeek1017；先独立 Caption，再按配置检查生成异常（全段、结尾、疑点/中段），最后核对原指令和完整生成要求。
- **输出**：完整 Caption、画面疑点及证据帧、逐项任务判断、实际请求和耗时；未人工确认。
- **扩展方式**：增加标注任务保持可见证据、模型版本、Prompt 和原始响应；共享模型走显式服务适配。
- **当前边界**：同一模型多次检查，不是多模型投票或物理真值。没有打开生成异常检查的旧批次不算已执行。

### 标注后切分

实现位置：`drone_pipeline/tasks/segmentation`。

- **输入**：源视频、窗口边界、对齐结果、标注结果或明确失败状态
- **具体处理**：fixed：最长 10 秒；hybrid：镜头候选 + 时间硬边界 + 10 秒上限。FFmpeg trim/setpts、libx264、CRF 18、preset fast
- **输出**：Segment MP4、逐帧 JSONL、轨迹和标注引用；保留短尾片段
- **扩展方式**：事件切分在 event_clip 增加经确认的事件区间合同、边界测试与实现，再开放配置；未知策略必须报错。
- **当前边界**：fixed / hybrid 已实现。纯镜头 scene_only、事件/任务/动作切分待实现；不能把镜头切换当作任务完成。

### 转换与发布

实现位置：`drone_pipeline/tasks/conversion`。

- **输入**：文件产物、轨迹、标注、处置状态与复核记录；ROS 分支输入点云分块
- **具体处理**：Manifest Schema、哈希、原子写入、版本冻结；ROS 分支独立栅格统计投影
- **输出**：不可变 review 数据包；或 BEV 数组、PNG、预览视频与帧映射
- **扩展方式**：新增导出格式只消费已定义的产物合同；重新复核后发布新版本，不覆盖旧版本。
- **当前边界**：review 包不是训练集验收。HDF5/DataLoader、TOS 视频发布未完成；几何单位和标定仍需确认。

### 评估与验收

实现位置：`drone_pipeline/tasks/evaluation`。

- **输入**：冻结文件、模型原始响应、源文件、指定 Marquez Run
- **具体处理**：独立回读哈希与数量、源帧索引、语义证据；查询真实输入输出关系；统计持久化事件耗时
- **输出**：验收报告、失败原因、各阶段耗时与样本处置统计
- **扩展方式**：每个新算子提供失败样例和独立检查；声明文件验收、语义质量、人工意见、训练准入四类结果。
- **当前边界**：当前小样本证明功能链路；业务精度、全库吞吐、300 条批量评审尚未完成。

### 公共基础层

实现位置：`common`。

- **输入**：任务上下文、文件引用、模型请求、运行事件
- **具体处理**：BaseTask / BaseWorkflow、TaskResult、注册表、JSONL I/O、哈希与原子写、OpenLineage outbox
- **输出**：统一状态与错误码、产物引用、持久化事件、可重复回读的文件、阶段与子步骤计时
- **扩展方式**：通用机制在 common；数据集专属字段与模型算法留在分支。复用合同，不复制一份存储或血缘实现。
- **当前边界**：共享视觉接口已做 SpatialVID 小批实测；上下文容量需按部署配置确认。服务端多机优先级调度不由客户端实现，服务内部排队和推理未分开观测。

### 配置与数据合同

实现位置：`drone_pipeline/configs`。

- **输入**：来源、任务参数、选用模型、工作流 profile
- **具体处理**：显式配置、参数摘要、Asset / Episode / Segment / Dataset / Generation 五类 Schema
- **输出**：可核对的执行计划、输入合同和版本化参数
- **扩展方式**：新增来源配置与验收样例；模型通过 backend 选择，不改变主流程顺序。
- **当前边界**：来源配置尚未覆盖全部采集设备；旧 WM/WAM 未全部迁入统一合同。

### 复核与回查工作台

实现位置：`web/backend`。

- **输入**：冻结清单、视频、轨迹、模型证据和历史版本
- **具体处理**：只读查询与同步播放；显式人工操作追加 Review 记录，再发布新版本
- **输出**：逐帧来源、人工意见、版本对照；流程、代码架构与实际执行可视化
- **扩展方式**：页面通过清单和查询服务读产物，展示新增算子的真实状态；不在浏览器启动算法。
- **当前边界**：真实样本仍需人工复核；生产级鉴权、多租户和公网发布未完成。

### 部署与平台接入

实现位置：`deploy`。

- **输入**：模型环境、服务配置、持久化目录与授权资源
- **具体处理**：当前服务器独立模型环境；Marquez + PostgreSQL；本地文件与持久化 outbox
- **输出**：可访问的模型/血缘服务与部署检查记录
- **扩展方式**：LAS/EMR 以现有 CLI 或镜像为入口；保留相同清单和事件合同，先联调存储路径、重试与 Run ID。
- **当前边界**：LAS/EMR、业务 PG、VKE、ByteHouse/Catalog 和 TOS 本次均未完成平台交付；职责、费用、运维待确认。

### 人标分类与物理画面筛查

实现位置：`drone_pipeline/tasks/annotation/vlm_caption/feedback_criteria.py`。

- **输入**：原视频证据帧、PTS、排除两项后的类别定义；不将人标答案或原指令送入模型
- **具体处理**：复用视觉调用与工作流；三路分类观察→具体异常证据→异常候选/待确认/未检出；不因类别存在直接剔除
- **输出**：类别、自由原因、原回复、证据时间、候选剔除清单；复用人标页面对照历史版本
- **扩展方式**：任务配置选择operator；沿用原工作流冻结、哈希校验、恢复与outbox。
- **当前边界**：实现完成不等于本批推理、血缘交付或人工验收通过；历史分类映射不冒充新模板重跑。 自动局部证据对照先做20条开发、40条留出；人标不足或未达门槛不能启动360全量。

### 独立模型筛查对照

实现位置：`drone_pipeline/tasks/evaluation/dataset_statistics/model_experiment.py`。

- **输入**：冻结的视频哈希、抽帧、各路模型原回答
- **具体处理**：同源校验、三路独立检查、单图入口显式时序拼图适配、原回复复算
- **输出**：独立实验分页、筛选清单、原请求与拼图、耗时、完成状态
- **扩展方式**：保持原来的标注与评估职责；入口能力变化单独记录
- **当前边界**：拼图改变输入分辨率；不是严格模型单变量比较；人工正确性另验

## 4. 新增能力的固定做法

| 变化 | 修改位置 | 必须验证 |
|---|---|---|
| 新数据来源 | 来源适配、configs/sources、接入合同 | 原始 ID/哈希、模态、时间轴、失败隔离 |
| 新模型后端 | 对应 tasks 适配器、模型配置 | 明确帧映射、输出数量、版本、超时与缺失值 |
| 新切分策略 | segmentation，必要时复用预处理索引 | 边界覆盖、短尾、不跨硬边界、片段回查 |
| 新业务流程 | workflows + FAMILIES | 复用注册算子，显式依赖、状态、恢复与血缘 |
| 新平台环境 | deploy、启动配置、存储适配 | 文件可达、幂等重试、Run ID、持久化和费用责任 |

统一连接点：输入引用与参数 + TaskContext → TaskResult（产物引用、执行状态、质量、错误码）。数据对象为 Asset → Episode → Segment → Dataset Version。生成端通过不可变 generation Manifest 交接。

新增算法不用重搭血缘；每阶段通过公共适配记录输入输出、参数和版本。断线补事件，已校验产物继续复用。流程改动创建新 Run，不改写历史快照。

## 5. 架构如何避免再次偏离

`AGENTS.md` 约束职责和主顺序。`configs/architecture.json` 为图、代码树和模块说明提供同一份清单。检查会读取实际文件、算子注册表和 Workflow 中的 steps，拒绝目录缺失、入口退回兼容层、顺序改变或假实现。

```bash
PYTHONPATH=runtime python -m drone_pipeline.framework architecture
python scripts/maintenance/export_architecture_docs.py --check
PYTHONPATH=runtime python -m pytest runtime/tests/test_architecture.py -q
```

源码结构检查不替代模型、数据质量和生产验收。最新 200 条多来源样本的实际结果、算法和启动方式见 [CAPTION_BATCH.md](CAPTION_BATCH.md)，从入口读代码见 [READ_CODE.md](READ_CODE.md)。早期验证记录保留在 [VALIDATION.md](VALIDATION.md)、[OPERATOR_POC.md](OPERATOR_POC.md) 和 [SPATIALVID_BENCHMARK.md](SPATIALVID_BENCHMARK.md)，其中计划数不能当作完成数。中文展示规则见 [DISPLAY_EVIDENCE.md](DISPLAY_EVIDENCE.md)。

## 6. 平台对接边界

当前文件和 Manifest 在服务器 `/diff`；Marquez 使用 PG 保存血缘。本次未交付业务 PG 登记查询、LAS/EMR 运行、VKE 运维、ByteHouse/Catalog 或 TOS 视频发布。它们是外部平台接入项，不能在图上标成完成。

建议平台先调用现有 CLI 或镜像，联调一条真实样例：输入可读、结果可回读、业务登记、血缘上报与失败恢复。业务表字段、运行 ID、接口实现、部署维护和计费分别约定，不因开通数据库就默认业务接口已交付。

本页由 `scripts/maintenance/export_architecture_docs.py` 生成；修改架构清单后重新生成并检查。图由 `tests/architecture_browser.cjs` 从同一交互页面导出。

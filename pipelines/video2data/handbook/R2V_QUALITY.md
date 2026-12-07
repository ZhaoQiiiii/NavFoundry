# R2V 参考视频增强与 MaaS 接入

这条分支用参考视频做画面增强对照。当前实际接入的是 Motion Lab 的 **Open-H3 Regenerate 2K**，不是一个已证明支持任意场景改写的 R2V 接口。每条都分别记录：调用是否成功、改变是否符合要求、原内容是否保留。

## 输入到输出

```mermaid
flowchart LR
    A[原视频及来源哈希] --> B[固定时间范围与裁剪 / 24 fps]
    B --> C[MaaS 上传参考视频]
    C --> D[指定 Prompt / 分辨率 / Seed]
    D --> E[任务 ID 查询与视频下载]
    E --> F[既有 media_quality 算子]
    F --> G[原片与成片对照 / 时间点复看]
    G --> H[generation Manifest / review only]
```

普通素材按三类要求测试：材质写实、背景替换、天气与光照变化。一次只改一类要求，其他内容尽量保留。至少保留一个相同输入、Prompt、Seed 的独立重复请求，以检查复现表现。重复请求要有新的任务号，不能把缓存当成第二次真实实验。

输入准备会去掉音频，并明确记录裁剪位置、开始时间和时长。新视频不继承源位姿、相机标定、物体真值或训练准入。帧数相同只证明时间结构相近，不证明动作和几何正确。

## 代码归属

| 位置 | 职责 |
|---|---|
| `tasks/processing/standardize/r2v_reference.py` | 标准化参考片、记录源文件与变换，拒绝覆盖旧结果 |
| `nav_generation/maas_v2v.py` | 登录、上传、提交、查询、同源下载；登录信息只存内存 |
| `workflows/generated_video_to_review/r2v_quality.py` | 批次冻结、任务恢复、顺序提交与结果收据 |
| `tasks/evaluation/dataset_statistics/r2v_quality.py` | 复用完整解码和画质检查、冻结交接、独立验收 |
| `pipelines/video2data/web/backend/r2v_quality.py` / `pipelines/video2data/web/frontend/pages/r2v_quality.html` | 发布独立媒体目录，前后并排、耗时、证据时间点 |
| `pipelines/video2data/scripts/generation/run_r2v_quality.sh` | 各步骤的统一启动入口 |

未改原视频主线的接入、预处理、对齐、标注、切分、导出顺序。增强产物通过已有 `generation_manifest.schema.json` 交接。旧生成分支继续用来源压缩包哈希；多文件来源使用 `source_manifest_sha256`。

## 运行环境和独立启动

Python 3.10+，FFmpeg / ffprobe，以及项目已有依赖。基础质检需要 OpenCV、NumPy，合同验收需要 jsonschema。生成本身运行在 MaaS，本地只准备输入、接收视频和做基础扫描。本轮未取得服务端 GPU / 显存监控，不能用某个文本模型的健康接口推断这个视频服务的资源用量。

在仓库根目录执行。`PIPELINE_PYTHON` 指向装好依赖的 Python；`PLAN` 和 `RUN` 使用自己的绝对路径。账号密码从终端交互或已有环境变量读取，不写进脚本和计划文件。

```bash
# 整理参考片；sources 配置需要 id、path，可选 start_s、duration_s、crop_xywh。
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh prepare --config "$SOURCES" --output "$REFERENCES"

# 首轮、恢复和查询；恢复只查已提交任务，已校验成功文件不再次生成。
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh run --config "$PLAN"
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh resume --config "$PLAN"
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh status --config "$PLAN"

# 对已返回文件做扫描，可在批次尚未全部返回时运行。
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh assess --root "$RUN"

# 全部计划项进入终态后再冻结并独立验收。
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh freeze --root "$RUN"
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh verify --root "$RUN"

# 仅服务单独导出的 public 目录，不把运行目录或仓库整个暴露出去。
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh publish --root "$RUN" --output "$RUN/public"
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh serve --root "$RUN/public" --host 0.0.0.0 --port 8150
```

实验计划包含 `service`（origin、login_origin、preview_port、ca_file）、`root` 和 `cases`。每个 case 固定 id、source_id、reference、source_record、category、prompt、prompt_zh、width、height、fps、seed 和 repeat_of。服务证书必须是经过核对的公有证书；不全局关闭 TLS 校验。提供的网页网关和底层模型地址不是同一个概念，不能把预览网关当 OpenAI 文本接口调用。

## 恢复与验收规则

- 提交前先落盘 `submission_unknown`，收到任务号后才转为排队。提交超时且无任务号时停止自动补交，先在服务任务历史查证，避免重复付费。
- 已有任务号时恢复查询；失败和未知项单独保留。没有无限自动重试。
- 用户调整要求时，用 `selection_update.json` 记录停止原因和未提交项目；不删除原计划，不隐藏已提交结果。此时分别报告计划数、已验收数和未执行数，不能声称原计划全部完成。
- 账号和 Cookie 不落盘；公开页只复制指定输入、输出和白名单结果字段。
- 既有画质算子检查完整解码、帧数、PTS、清晰度、亮度和帧差。灰色白模容易触发低纹理和近静止提示，这些不是生成异常的真值。
- 视觉复看写入 `visual_reviews.json`：结论、具体观察、时间点、复看方式。助手复看与人工验收分开；不把完成状态当成质量通过。
- `verify` 核对全部任务号、输入输出哈希、服务原收据、画质检查和交接合同。失败项或缺失文件不会被标为验收完成。
- 本分支保留文件级来源链；未向血缘服务投递事件时不宣称已在 Marquez 可查。

代码检查：`PYTHONPATH=pipelines python -m unittest discover -s pipelines/video2data/tests -t pipelines -p test_r2v_quality.py`。测试里的伪服务只验恢复逻辑，不进入真实模型效果统计。

## 排查主体被改画的问题

2026-11-05 对小飞机案例核对了网页请求、实际模型入口、后端输入文件、Prompt 对应的文本缓存及下载文件哈希。该入口实际转发给 `Open-H3-Regenerate-2K`；当时后端只读取 `input_video`、`prompt`、宽高、FPS 和 Seed，固定三步。客户端增加 `strength`、`negative_prompt` 等字段并不会自动获得这些能力。

这次去掉正向描述中的“不要鸟、不要羽毛”，同参数真实重跑一条，仍没保住小飞机的结构。因此已排除漏传 Prompt、拿错视频和返回旧文件，不能再把这条失败归结为文案写法。较高的重绘噪声与低纹理、小尺寸主体是待验证因素；需要后端提供可调保形参数或适用的视频编辑模型后再对照，不能把假设写成已修复。

排查材料放在运行目录的 `diagnosis.json`，页面单独展示已核实事实和未确认原因；它不改变视觉复看结论。生成后的原始回复、视频和历史失败仍保留。

## 多素材扩大验证与页面

2026-11-05 扩大批次使用 9 个参考片段：6 个互不重复的小飞机回合，以及3段普通环境。每个片段分别验证材质、背景和光照，共27项；另做3次同输入、Prompt和Seed的独立复跑，总计30个生成任务。重复不计作独立素材，灰底与蓝天版的同一回合也不重复计数。结果是否完成以该批 `index.json` 为准，不按计划数报告完成量。

页面可同时按素材与类别筛选，每20秒读取更新；播放时暂缓刷新。可展开8组同时间输入/输出帧，结论分别说明要求的变化、原主体保持和连续性。关键帧观察有盲区，不能冒充整段人工验收。可在每条目录提供 `visual_evidence.jpg`，发布器仅将其作为对照图复制，不据此自动评定成功。

## H3 首帧快速生成入口

2026-11-06 在同一工作流增加显式 `generation_mode: "i2av"`。此模式上传 `conditioning_image`，调用 `/api/generate-image`；`reference` 只保留来源视频用于回看，不发送其运动。旧视频重绘模式不变。两种模式不能当作同一实验，首帧生成也不等同于先编辑首帧。

新增 case 字段：`conditioning_image`、`conditioning_image_sha256`、`source_frame_index`、`original_source_pts_s`、`model`、`num_frames`、`steps`。原视频选段的第0帧不一定是完整源视频的第0帧，因此额外记录原视频时间。恢复身份包含输入图片哈希和生成参数，改图或改参数后不得复用已完成项。各阶段仍使用上面的统一启动脚本。

快速规格实测为768×432、73帧、24fps、4步，返回约3秒视频。30条为9个首帧分别做三类变化，再各补一次同参数独立复跑；每类10条，实际独立素材仍是9个。30条生成总用时约258秒，平均调用8.59秒、服务端推理6.90秒。这是本轮观测值，不是服务时延承诺。

接口回执为 `MiniMax-H3-bf16-v11` / `i2av`。此入口把图片作为固定首帧，变化主要发生在后续画面；不能把它写成已经支持“修改首帧后保持原视频运动”。本轮助手关键帧复看25条部分达到、5条未达到，没有一条被宣布为完全保形或训练合格。原始模型回执、源文件哈希和生成文件保留；三次同参数复跑任务号不同，但成片哈希与各自首轮一致。

页面同时提供实际输入图片、生成视频、完整Prompt、原始来源时间、耗时和关键帧观察。工程验收另查图片哈希、服务实际输入、实际任务类型、模型与参数、73帧完整解码，不用视觉结论替代收据验收。

### 先改图，再生成

H3 单图路由目前根据图片数量自动选任务：1张为 `i2av`，多张为 `ref2av`。部署的 Motion Lab 没有图片编辑接口，不能把“改外观”写进视频Prompt就当作已经改好了首帧。

单条改图验证先通过独立 image_gen 将小飞机改为橙色，再上传编辑图片，H3只负责生成运动。case可附 `source_before_edit`、`source_before_edit_sha256` 和 `image_edit` 来源说明。发布页并排显示原图、实际条件图和视频；独立验收核对两张图的哈希与服务实际收到的素材ID。原图与编辑图均保留，原轨迹不继承。

2026-11-06 单条服务端上传文件哈希与编辑图一致，视频Prompt摘要也一致；73帧成片的首帧及后续所查关键帧均为橙色小飞机。H3调用8.68秒，其中推理6.89秒。先改首帧的链路已验证，但后续机体细节仍有重画，不等于保形或训练准入通过。

## 普通环境：MiniMax修改、生成，再给Caption

这条分支只验证普通建筑、树林、水面、空街景的画面质量。底片由MaaS H3文生视频生成；取底片两张原帧，用原生`ref2av`生成带材质/背景/天气变化的短预览，再取该预览的第一帧，用`i2av`生成最终约3秒成片。它不是独立的图片编辑API，也不使用外部图像生成工具。

`scene_variations.py`在既有工作流目录中编排各步，最终i2av复用原`r2v_quality`的恢复和收据校验。修改预览与最终生成分别保留任务号。`annotation/vlm_caption/scene_caption.py`只给成片首、中、尾等原帧，使用显式配置的共享视觉模型生成完整中文段落；不提供生成Prompt来诱导描述。原回答、实际返回的模型名、证据帧和耗时留档，Caption与视频哈希绑定。

页面并排展示底片首帧、改后首帧和最终视频，并列出场景修改Prompt、视频Prompt、参考用户Prompt的普通环境摘录、Caption与各步耗时。修改步骤、最终生成和标注可能交错执行，因此各条耗时不能相加当作整批墙钟时间；恢复等待也不能当作纯模型推理耗时。

批次计划冻结后，用户改变尚未提交内容时，新建后续批次保存新计划，已提交项按原任务号恢复，成功结果不重跑。合并页面按稳定case ID展示同一计划的50条，原有批次不改写。

入口继续沿用统一脚本，账号、密码和共享模型Key仅通过环境或交互提供：

```bash
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh scene-run --profile "$PROFILE"
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh scene-verify --root "$BATCH"
```

独立验收核对每条修改与最终生成的任务号、实际参数、两张参考图哈希、成片完整首中尾帧、Caption所读的视频哈希与真实模型回答。工程完成不等于材质、几何、自然运动或训练准入通过。

2026-11-06 普通环境批次已真实返回50条成片和50条Caption，4段底片扩展为50个案例。前6条保留已启动方案，后44条参考用户提供的不同Prompt，只提取普通环境、材质、天气和光照内容。全批共有104个H3任务（含4段底片），Caption有1次HTTP503失败，单独补标成功，未重跑视频。修改场景、最终生成、Caption调用耗时中位数分别约40.2、9.2、4.6秒；模型请求、客户端恢复等待与整批墙钟时间分开记录。

结果表明这套H3多参考图路径能够生成新的普通场景，但不能保证局部修改范围和原几何严格不变：有整体换景、额外物体和曝光漂移，少数Caption也遗漏了光照变化。输入还存在原有天气要求与追加参考描述叠加的情况，因此不能只归因于模型能力。页面保留全部结果和关键帧说明；对限定修改范围的复看结论不等于新场景质量准确率。后续对照应先统一每条的环境和天气要求，再比较是否能保持布局。

## 独立游戏美术：直接采用完整参考生成视频

`output_mode: direct_reference` 使用三段新建的虚构飞机模型展示底片：白模、风格化游戏、写实民用模型。飞机是放在展示台上的游戏道具；动作允许重生成。配置在 `pipelines/video2data/configs/base.yaml` 的 `tasks.game_art_variations`，可在派生 YAML 中覆盖，不读取历史目标视频或其标注。

```mermaid
flowchart LR
    A[MiniMax新建游戏底片] --> B[实际第0帧与1.5秒参考帧]
    B --> C[保持项＋单项变化要求]
    C --> D[MiniMax ref2av完整视频]
    A --> E[FFmpeg成像效果]
    D --> F[完整解码与画面复看]
    E --> F
    F --> G[只观察成片的Caption]
    G --> H[原片／参考帧／成片／耗时／结果清单]
```

与旧普通场景流程的区别是：`ref2av` 已经返回完整视频，直接使用这份结果，不再取首帧重新 `i2av`。计划50条包含38条模型生成变化和12条本地成像效果；3段底片另外计数。成像效果有模糊、压缩、固定Seed噪声和先降分辨率再放大，回执记录真实滤镜、编码器、码率与FFmpeg版本。它们不是新的独立动作。

准备计划后可逐步启动。`SERVICE_PROFILE` 是本机已验证的服务配置（包括证书和Caption入口），`BATCH`、`PUBLIC` 使用新的绝对路径；不填凭据到JSON。MiniMax账号和密码从环境或交互读取，Caption Key使用 `PIPELINE_MODEL_API_KEY` 环境变量。

```bash
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh game-prepare --service-profile "$SERVICE_PROFILE" --root "$BATCH" --public-output "$PUBLIC"
PROFILE="$BATCH/profile.json"

# 底片单独生成，已有且哈希相同的底片直接复用。
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh scene-run --profile "$PROFILE" --stage bases

# 首条橙色飞机验证；看过完整视频后再扩量。
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh scene-run --profile "$PROFILE" --stage generate --case 01_white_model_material_orange
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh scene-run --profile "$PROFILE" --stage caption --case 01_white_model_material_orange

# 生成、标注、发布可以分别运行；all将三步串联，Caption两路。
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh scene-run --profile "$PROFILE" --stage all
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh scene-run --profile "$PROFILE" --stage caption
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh scene-run --profile "$PROFILE" --stage publish

# 复看结果写入run/visual_reviews.json后冻结，再独立核验。
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh assess --root "$BATCH/run"
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh freeze --root "$BATCH/run"
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh scene-verify --root "$BATCH"
```

Caption使用游戏美术专用观察说明，不接收生成Prompt，不判断导航或指令完成。失败回答保留在 `caption_attempt_*`，成功回答再发布到 `caption/`；只补Caption时不重新生成视频。

页面使用相同的发布器，增加参考帧、多类别筛选、实际生成／后处理名称及JSONL导出。逐条复看记录“达到、部分达到、未达到”、具体时间与原因；完成生成不等于画面通过。独立验收重新解码底片参考帧和成片首中尾，核对38／12来源、实际模型回执、Caption视频哈希与冻结清单。

### 2026-11-06 实测结果

50条视频和50段Caption全部返回，独立文件与原回复核验50/50通过，50份成片文件哈希互不相同。共3段底片、38条MiniMax参考生成变化、12条本地成像版本；成功H3任务合计41个。不要把它们当成50种独立动作。

| 处理方式 | 达到 | 部分达到 | 未达到 |
|---|---:|---:|---:|
| MiniMax参考生成（38条） | 18 | 9 | 11 |
| 本地成像效果（12条） | 11 | 1 | 0 |
| 合计 | 29 | 10 | 11 |

上述是助手对0、0.75、1.5、2.25、3.0秒关键帧的美术要求复看，不是准确率或人工最终验收。完整解码、真实回执、Caption请求摘要和原回答另行独立核验；核验过程不调用模型。

生成、后处理、Caption调用耗时中位数分别为45.7秒、0.4秒、4.7秒。有效批次从首条变化开始到最后Caption保存约30.5分钟，含首条复看等待；之前的底片准备与失败排查另计。初始一次越界Seed请求返回推理错误，失败记录保留，换有效Seed后同输入成功；适配器已增加提交前的32位Seed检查。

换色和部分背景替换比较稳定，风格化及写实模型通常比无纹理白模更容易保持。主要问题是背景渐显、额外重画涂装和座舱、雾被画成一阵烟雾，以及转动后翼尖出画。部分测试要求与原场景相近，新增变化不明显，不能全部归因于模型能力。Caption能描述主要场景，但会漏掉轻微成像影响，也会误判机翼位置、桨叶数和转向词，页面保留这些说明。

本机结果页：`http://192.168.71.182:8150/game-art50/`。每条可看原片、两张实际参考帧、完整Prompt、成片、Caption、参数、耗时和关键帧；支持下载逐条JSONL及汇总JSON。首条失败记录另保留在该页的 `initial-pilot/` 子目录，未覆盖或删除。


## 本地参考片小批质量对照与服务帧数规整

`local-pilot-prepare` 接收 Prompt JSONL、本地来源清单及已有服务配置，冻结原始 Prompt，保存实际采用的环境摘录、改写说明、来源视频哈希和两张实际参考帧。它只准备画面质量试验；不是主体保形、动作保持或训练数据交付。原 Prompt 和实际生成 Prompt 在页面分别展示。

本轮明确选择 `minimax-h3-pro5000-1-dynamic` 的 `ref2av`，不走 2K Regenerate。已观察到24fps的361帧请求在服务接受时被规整为362帧：客户端仅接受这一已核实的明确组合，保留请求与实际值及原因；模型、Prompt、其他帧数变化仍拦截。验收同时核对提交收据、最终收据与实际解码帧数。服务返回complete仅表示服务完成；通过参数检查、下载、解码及哈希后，客户端才显示已返回。

2026-11-06本地参考试跑原计划6条，返回2条后停止其余4条未提交项。两条都生成了新背景，但主体和动作也被重画，关键帧复看均为未达到；不能用来宣称已实现主体保持式替换。首条因帧数校验中断后按原任务号取回，没有重复生成。页面显示约15秒的实际规格，不套用旧版3秒文案；首条客户端耗时含诊断等待，推理耗时单列。

运行入口继续使用 `run/resume/assess/freeze/verify/publish`。新增准备入口为：

```bash
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh local-pilot-prepare --prompts "$PROMPTS" --sources "$SOURCES" --service-profile "$SERVICE_PROFILE" --root "$RUN" --public "$PUBLIC"
```

来源清单是JSON数组，每项记录id、label、path、sha256、archive、member。凭据不进入配置。既有真实来源与原视频不修改，历史结果保持冻结。

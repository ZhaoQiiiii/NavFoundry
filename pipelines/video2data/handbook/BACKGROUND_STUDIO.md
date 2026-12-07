# 视频换景操作页

## 怎么用

1. 启动操作页，打开 http://127.0.0.1:8151/ 。
2. 上传普通民用MP4（0.3—60秒、最高4K、256MB以内）。系统保留原片，并取20%、50%、80%位置的实际原帧。
3. 在三张参考帧里分别框住完整飞机，留一点边缘。可以不框，但原背景更容易被带入。这里没有自动检测或其他模型调用。
4. 选择小型四旋翼／小型固定翼、背景、天气、飞行方向及1—3条数量。展开查看实际Prompt。
5. 点开始。一个账号串行生成；返回后点“看原片与结果”。关掉网页不会停止后台任务，退出服务会中断本地查询。

固定使用MiniMax H3 Pro5000的ref2av，可选640×480或1280×720、24fps、默认8步（页面可选1—100步）；可选124帧（约5.17秒）或362帧（约15.08秒）。不使用2K Regenerate，不使用图片生成模型。外观参考＋动作要求重新生成，**不保证原动作和机身逐帧保持**。运动方向是用户选择的要求，不是自动观察得到的Caption。服务返回不是视觉验收；原文件、参考框、Prompt、种子、原始服务回执与输出哈希均保留。

## 启动

依赖：Python、OpenCV、Pillow、ffmpeg/ffprobe，以及本仓库依赖。在派生 YAML 中覆盖 `tasks.background_studio`，填入本机持久化目录、单独公开目录和已经核验的MaaS证书路径；VLM 默认关闭，需要时设置 `tasks.background_studio.vlm.enabled: true`。不要把账号密码写进配置。

```bash
PIPELINE_PYTHON=/absolute/path/to/python pipelines/video2data/scripts/generation/run_background_studio.sh --config /absolute/path/to/studio.yaml
```

`--config` 使用派生的统一 YAML；旧的独立 JSON 服务配置仍可读取。

终端会隐藏输入账号、密码；也可由运行环境提供R2V_MAAS_USER、R2V_MAAS_PASSWORD。配置及数据留在work或其他非Git目录。默认只绑定127.0.0.1。需要同WiFi上传生成时，在配置中设置 `listen_host: "0.0.0.0"`、`allowed_hosts: ["本机私网IPv4"]`，然后访问 `http://本机私网IPv4:8151/`。不设置公网转发。最多12个等待或正在处理的任务，共用单队列，最多2个同时上传解码；每次最多3条。任务、原片和结果对团队可见，网页不包含MaaS凭据。

`--background` 会先隐藏输入凭据，再让服务脱离终端运行，凭据只传到子进程环境、不写文件；进程号与运行日志放在工作目录。保持电脑开机且不要休眠。重启后需要重新启动服务。WiFi或IP改变时更新allowed_hosts和public_url；127.0.0.1只代表访问者自己的电脑。

结果仍可放在已有只读站点，配置public_url后分享按钮使用这个地址；旧试验链接由服务器跳转，不硬编码同事电脑的localhost。

## 文件和接口

- 工作流：`video2data/workflows/generated_video_to_review/background_studio.py` 负责验证选择、冻结计划；原帧提取与裁剪复用processing/standardize/r2v_reference.py；调用已有r2v_quality执行器。
- 操作页／队列：`pipelines/video2data/web/backend/background_studio.py` 与 `pipelines/video2data/web/frontend/pages/background_studio.html`；单账号单队列。
- `uploads/<id>/`：原视频、三张原帧与哈希；`jobs/<id>/plan.json`：不可变生成要求；`cases/`：回执、输出、解码检查；public/runs/<id>/：已有前后对照页。
- POST /api/upload 接收原始MP4字节；POST /api/preview 只预览Prompt；POST /api/generate 接收upload_id、唯一request_id、选项和三个归一化[x,y,w,h]框；GET /api/state 返回进度；POST /api/resume 仅恢复原任务。
- 所有写请求要求同源Origin和X-Studio-Request:1；操作入口只接受localhost与配置的私网Host；写入要求Origin协议和Host匹配，防止跨站提交。局域网HTTP使用getRandomValues生成幂等请求ID，不依赖仅安全上下文可用的randomUUID。服务不记录凭据或完整HTTP请求。

## 中断和失败

已有job_id时只查询原任务，已成功且哈希一致的输出直接复用。重复的request_id返回同一任务，不再次创建。重启后运行中任务标为中断，可点击恢复；等待队列继续处理。失败或submission_unknown不会静默重发，需要先查明服务端情况。尤其是409账号正在生成时，保留拒绝记录，不通过开更多线程强行提交。不要同时从另一页使用同一账号提交生成。

视觉复核保留在已有结果页。只有人工／助手真实复看后才填写visual_reviews，再使用原有freeze/verify进行交接；操作页不会伪造视觉结论来通过验收。

## 独立VLM步骤

配置 `vlm.observer` 和 `vlm.rewriter` 后，改为 Qwen3.8 抽13张首中尾原帧写描述 → DeepSeek据描述和所选要求改写H3 Prompt → H3生成 → Qwen独立观察输出。DeepSeek接收的是描述与要求，不把它标成直接看过视频。默认观察不带生成要求，避免把要求当成事实。抽帧检查不能证明帧间没有异常。

两个配置均沿用common.inference.SharedModelClient的endpoint、allowed_endpoints、mode、model、revision、api_key_env等字段；凭据只放启动进程环境。`tasks.background_studio.vlm` 保留 Qwen 观察与 DeepSeek 改写配置：固定通过8070的deepseek-h20实例，实际返回 `deepseek-v4.1-flash-1017-h20`，保存backend与模型回执。统一轮询池不保证每次命中该实例。VLM 未启用时提取结果不含 `vlm`，服务保持历史模板模式，页面明确标注；启用后才向服务传入 observer/rewriter（不带 `enabled` 字段）。本次实际部署已要求VLM，Key缺失时暂停提交；有效Key放在进程环境中，重启时须重新输入。

--background启动时会额外隐藏输入MaaS VLM Key；空输入可打开历史结果，但不能提交新生成。401属于API鉴权失败，与SSH known_hosts无关。

源码：tasks/annotation/vlm_caption/background_studio.py；记录在jobs/<id>/vlm/source_qwen38、vlm/rewrite_deepseek及cases/<id>/vlm_qwen38。原回答、请求摘要、源视频哈希、模型名、耗时与backend收据分别保留；失败时不提交H3，历史结果不覆盖。页面模型检查只是复核候选，不自动替代人工确认。

固定种子：工作流支持给每个样本传入seeds数组，数量须与生成条数一致；100条批次使用1—100并保存seed_map.json。服务端模型、LoRA、GPU分组和flow shift须以真实部署及回执核验，客户端的分辨率和种子不能代替服务端配置。


## 同事调参（2026-11-10）

操作页第二步展开“高级设置”，可以修改完整 Prompt、采样步数和起始 Seed。开启手动 Prompt 后，该全文优先，切换背景/天气下拉不会覆盖它；点击“恢复当前选项的模板”可返回默认流程。自定义全文时，下拉选择只作任务分组，不是额外施加的生成条件。

“Prompt处理”选“不改写，原样交给H3”时，仍执行 Qwen 原片观察及生成结果检查，但跳过 DeepSeek 改写。开启改写则将自定义全文作为改写要求，并一并保留到最终请求。任务列表可展开“实际提交的Prompt与参数”查看完整文本、步数、Seed、尺寸和帧数；是否完成另看任务状态。

建议一次只改一个参数：固定原片、框选、Prompt和Seed，先比较4步与8步；再比较其他步数。多条生成时Seed从起始值逐条加1，留空则随机。

当前服务公开支持1—100步动态请求，但训练检查点为4步、TP8；调整请求步数不能切换为原生8-step LoRA或双路TP4。flow shift、LoRA系数、GPU部署不在页面开放。上述验证是参数传递与页面功能验证，不代表不同步数的视觉效果已验收。

接口新增可选字段：`steps`（整数1—100，默认8）、`custom_prompt`（全文，最多8000字，空值使用模板）、`rewrite_prompt`（布尔值，默认true）；`seeds`延用每样本明确种子列表。所有参数冻结到新任务plan.json，旧任务不变。已有部署运行中不会自动热更新Python；确认队列空闲后重启服务。

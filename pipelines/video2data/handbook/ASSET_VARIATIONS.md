# 普通素材变化自动工作流

输入已有的民用产品或美术视频，分别做外观、背景、天气光照及成像效果。Pro5000只负责前三类的多参考图生成；模糊、压缩、噪声和低分辨率走FFmpeg。不是追踪或拦截数据增强工具。

**当前边界：**多参考图只提供外观，不传原视频的连续运动；模型仍可能改坏主体或动作。生成完成与视觉验收分开。不能承诺“主体和动作完全不变”，也不继承源轨迹或目标框。本地成像处理保留原动作，但仍会有编码和画质变化。

## 换素材与启动

在派生的统一 YAML 中覆盖 `tasks.asset_variations`，选择 `presets.asset` 或 `presets.civilian_flight`（也可改 `default_preset`）。修改 `sources` 中的视频路径、中文名称、英文主体描述及保持要求；`sha256` 可选，提供后严格校验。列表会整体替换；相对路径按声明它的 YAML 所在目录解析，示例路径是占位符，必须改成真实素材。`--preset` 可在命令行显式选择 preset。

四个变化列表可增删：`material`、`background`、`lighting`、`imaging`。清空某个列表就不跑这一类。每个源素材与每个变化各形成一条结果；不是把所有变化叠加成同一条。

```bash
export PIPELINE_PYTHON=/absolute/path/to/python
bash pipelines/video2data/scripts/generation/run_asset_variations.sh \
  --config /absolute/path/to/my_variations.yaml \
  --service-profile /absolute/path/to/verified_service_profile.json \
  --root /absolute/path/to/new_batch/run \
  --public /absolute/path/to/public/my_batch
```

`--config` 使用派生的统一 YAML；旧的独立 JSON 模板仍可读取。`--service-profile` 仍是外部的服务配置。

账号、密码在终端输入，或由现有 `R2V_MAAS_USER` / `R2V_MAAS_PASSWORD` 环境变量提供。配置和代码不存凭据。服务配置复用现有已核对的证书和MaaS入口。

同一条命令再次执行会恢复原批次。成功文件校验后复用，已提交任务按原任务号查询；失败或提交状态未知不会自动重复收费调用。修改素材、要求或运行代码后新建批次目录。

## 自动运行哪些步骤

1. 校验源视频，冻结配置与文件哈希；取第0秒、1.5秒的两张原帧。短片第二张取最后一帧，少于两帧拒绝。可在每个来源配置 `reference_times_s` 指定2—9个实际时刻；拒绝越界或落在同一原帧的时刻。
2. 生成外观、背景、天气版本；成像版本直接对原片处理。请求、实际模型、参数和任务号保留。
3. 发布已返回结果，页面可边跑边看。全部返回后自动做完整解码、帧数、PTS、画质和文件哈希检查。
4. 生成 `automation_result.json`、逐条原始回执与页面导出。默认不调用额外Caption模型；原有Caption入口仍可单独接入。
5. 视觉结论另写入 `visual_reviews.json`，再用原有 `freeze` / `verify` 冻结及独立核验。没有复看记录时不把样本放行。

页面保留原视频、实际参考图、保持项、变化要求、实际Prompt、成片、实际尺寸/时长、耗时和效果问题。发布目录只含白名单媒体及结果，不暴露整个工作目录。

## 模块对应

- 配置准备：`pipelines/video2data/scripts/generation/prepare_asset_variations.py`
- 一次启动：`pipelines/video2data/scripts/generation/run_asset_variations.sh`
- 执行与恢复：`video2data/workflows/generated_video_to_review/r2v_quality.py` 的 `auto`
- 四种成像算子：`video2data/tasks/processing/standardize/video_effect.py`
- 质检与验收：`video2data/tasks/evaluation/dataset_statistics/r2v_quality.py`
- 前后对照：`pipelines/video2data/web/backend/r2v_quality.py` 与同名HTML

本地后处理沿用源视频帧数、FPS和尺寸。低分辨率版本先降采样再恢复输入尺寸；模型生成的规格由 `generation` 配置决定，两者不能混为同一个时序合同。


## 飞行画面与展示台画面分开

需要飞机实际在场景中飞行时，使用 `tasks.asset_variations.presets.civilian_flight`，输入独立民用飞行参考片。这个 preset 采用地面观察视角，提供阴天海边与黄昏山地两个版本；不使用展示台旋转或大飞机航拍描述。参考时刻必须按自己的视频修改，避免取到没有主体的帧。它仍是多参考图重新生成，不能承诺原视频逐帧动作或严格几何不变。

已生成的展示台14条仅作为自动执行、成像处理和页面交付验证，不计入飞行画面需求验收。飞行试验单独保留，防止把两类结果混在一起。

## 原片描述、改图与H3单条对照

另一种试验使用已有 `i2av` 分支：助手根据原片写视觉描述，内置 image_gen 编辑首帧，再把修改后的首帧和动作描述交给 Pro5000 H3。它是动作趋势相似的新生成，不是视频运动保持。页面分别显示 `source_caption`、原首帧、改后图片、图像编辑 Prompt、H3 Prompt 和视频结果。原片没有作为连续视频传给H3；描述由助手完成时不记录成外部Caption API调用。

仅当现有结果与原片的动作、主体和画面差异被复看后，再决定是否继续。图像编辑使用的工具必须如实记录，不能标成MiniMax图片编辑。

# 360 条视频画面复查

本轮用 MaaS 的 `Qwen3.8-Flash-Next` 重新检查同一批 360 条原视频。不重新生成，不替换旧 DeepSeek 判断，不给模型看人标和生成指令。

排除的是“指令不符”和“初始图像不对”两项评估口径，**所有视频仍然检查**。混合标签保留其他原因；只剩这两类或缺少原因的历史记录，不当正常负例。

| 独立检查 | 输入与做法 | 输出怎么理解 |
|---|---|---|
| 无人机与前景机件 | 首尾覆盖，4 fps，最多 40 帧；先核对原帧 0，再跟踪实体 | 独立无人机、相机机身/旋翼、机械前景分别记录。存在不等于凭空出现，也不能脱离任务背景判断“无关” |
| 物体相对运动 | 同一组全段原帧；将物体与门框、地面接缝、墙角等对比 | 门、车、推车的运动不能跳过。正常运动和固定结构漂移另列 |
| 视角抖动 | 首、中、尾各 12 张连续原帧，保留原始 PTS | 只看小段内的短时不连续；小段之间跳过的时间不能算画面跳变。小段外的高频抖动未覆盖 |

每个发现都保存时间、原帧号、对象、参照物、观察描述、正常解释与生成异常判断。未知保留未知。页面分别显示人标、历史 V3/V6、本轮 Qwen；本轮未执行就显示未执行。

## 启动

先安装仓库基础依赖及 `requests`、`Pillow`、`jsonschema`、`openlineage-python==1.52.0`，确保 `ffmpeg` / `ffprobe` 在 PATH。

```bash
# 使用同一份人标对照清单及 360 个原视频。ROOT 指向新的实验目录。
pipelines/video2data/scripts/screening/run_visual_criteria.sh prepare --root "$ROOT" --human "$HUMAN_COMPARISON" --videos "$VIDEO_DIRECTORY"

# Key 隐藏输入，只留在进程内存；默认 16 个独立请求，客户端最多 32。
pipelines/video2data/scripts/screening/run_visual_criteria.sh run --root "$ROOT" --workers 16 --ask-key

# 只重试失败或缺失项；输入、帧、代码、参数及成功结果摘要必须匹配。
pipelines/video2data/scripts/screening/run_visual_criteria.sh resume --root "$ROOT" --workers 16 --ask-key

pipelines/video2data/scripts/screening/run_visual_criteria.sh report --root "$ROOT"
pipelines/video2data/scripts/screening/run_visual_criteria.sh verify --root "$ROOT"
pipelines/video2data/scripts/screening/run_visual_criteria.sh replay-lineage --root "$ROOT"
```

`index.html` 是结果页，`index.json` 是统计；`samples/<id>/<指标>/attempt_*/` 保存实际 Prompt、帧清单、原回复、耗时及解析。失败尝试保留。模型先通过连通性及第一条真实视觉调用，再提交后续任务。

代码分别位于原架构的 annotation 算子、evaluation 统计、workflows 编排和 review 展示，不改变主视频线顺序。历史五路筛查不修改。

## 对比口径

这轮换了模型、指标和抽帧，不能说是只改 Prompt 的 A/B。先看人标涉及的事实有没有被记录，再复核生成异常是否成立。人标“物体移动”与“违反物理规律”不是同一个标签；没有新的人工物理标签，不能用其直接算物理异常准确率。

文件/原回复验收、血缘交付、语义正确性分别记录。完整成功调用仍不等于人工确认，原视频不自动删除。

## 2026-10-30 本次实跑

全部 360 条、1,080 路均保存了 Qwen3.8-Flash-Next 原回复，源文件与结果文件摘要核对通过。首轮 16 并发，失败项有限补跑两轮、各 8 并发；没有重复计算成功项。

1,076 路通过严格记录校验，4 路缺少说明或首帧引用，等待复核。模型报出 2 条画面/生成异常候选、1 条无法确定，另 4 条因记录不完整未形成有效结论，353 条未检出明显异常。严格验收仍为 false，不能写成全部验收通过。

本轮还发现：运动分类有时填“物体相对运动”，文字却描述相机移动、画面坐标变化或物体静止。页面显示了冲突提示，不能按类别机械统计命中率。人标剩余问题 18 条，历史正常 265 条；77 条被排除的历史标签仍检查视频，但不作正常负例。木架视频仍需复核，不能据此宣称质量提升。

只读结果页：`http://192.168.71.182:8146/`（同 WiFi，本机服务）。OpenLineage 事件已入 outbox，当前 Marquez 通道未连通，尚未完成本轮图上回查。

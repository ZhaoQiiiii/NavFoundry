# 生成视频画面检查

输入仍是原视频、原指令和生成记录。处理顺序不变：预处理 → 对齐 → 标注 → 切片 → 复核发布。本模块加在 `tasks/annotation/vlm_caption/visual_audit.py`，由原有 `annotate` 入口调用。

## 模型具体看什么

1. 按原时间抽帧（默认 3 FPS、每窗至多 24 帧，含首尾），不带原指令，先写完整 Caption。
2. 用同一批图独立检查八类画面问题：视角、物体出现/消失、形状稳定、疑似穿模、运动连续性、接触/降落、通行间隙、相机与物体运动。
3. 每窗补看最后一秒，以及疑点附近一秒；没有疑点则补看中段。每次最多 24 帧，超过则均匀取样，明确记录是否覆盖该范围全部原帧。这不是逐帧通看全片。
4. 将观察、检查结果、原指令及实际生成 Prompt 的视觉要求放在一起逐项比对。声音要求不拿来做视觉验收。
5. 规则检查证据引用、要求覆盖和前后矛盾。有疑点或无法判断不能进自动筛选候选，保留原结论和理由。所有样本仍待人工确认，不自动删除视频。

同一个模型的多次调用，不是多模型投票，也不证明符合物理规律。透视、遮挡、出画及正常开口必须与变形、穿模区分；缺少尺度、机体外形和碰撞真值时不宣称安全通过。

## 配置和运行

旧配置不变；新批次显式设置：

```json
{"qwen":{"visual_audit":{"enabled":true},"sample_fps":3,"max_frames":24,"max_image_side":384,"max_output_tokens":3072,"truncation_retry_tokens":4096}}
```

这是合并到现有模型配置的字段，不是可独立使用的完整配置。共享模型地址必须在 allowlist，密钥只从 `api_key_env` 指定的环境变量读取。

沿用 `pipelines/video2data/scripts/pipeline/run_stage.sh` 或工作流 `step --stage caption`。变更配置必须创建新 Run；已发布版本不能修改。`pipelines/video2data/scripts/pipeline/run_batch.sh` 仍可顺序运行各组；批量准备时保留模板中的上述设置。

## 输出和验收

每窗保存总览、结尾和疑点/中段的 request、response、result，包含实际源帧、PTS、图像、模型返回和耗时；`visual_audit.json` 汇总疑点与无法判断项。后续一致性结果不能抹去前面提出的疑点。

Caption 导出带 `visual_audit`、`reference_requirements` 和证据目录。结果页分别展示任务判断与画面检查，证据图可以跳回视频；单步页也能看各项原因。旧版本显示未执行专项检查。

验收重新解析原响应、核对调用记录和输入要求，重算汇总结论。格式校验通过只说明文件及逻辑可核对，不是语义准确率。真实人工复核单独记录，`training_eligible=false`。

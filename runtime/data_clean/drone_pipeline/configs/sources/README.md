# 输入合同

视频源配置中每条记录包含 sample_id、kind、绝对 path、SHA-256、来源及授权说明。
kind 为 generated 时，生成意图保存在 original_instruction；如有生成清单，通过 upstream 引用其路径、摘要、Run 和 Dataset ID，不补造历史生成事件。
kind 为 spatialvid 时提供实际 sidecars（pose、intrinsics、frame_index 等），按原始行索引适配，不外推缺失轨迹。

独立 ROS 配置沿用 drone_pipeline.config.Config；Topic、坐标单位和时间源必须实际检查。
新来源先编写适配器和测试，输出这些合同，再进入既有 Workflow；不能只更改 kind 声称已适配。

业务路径、模型目录和环境变量在本地 runtime.local.json 中填写，不提交数据或凭据。

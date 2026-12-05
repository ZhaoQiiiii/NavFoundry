# 标准候选数据包真实产物验证（2026-12-03）

本次在用户提供的 RTX 4090 服务器上，使用本地当前代码的独立副本，补做此前因远端不可达而缺失的真实导出验收。没有重新运行 ViPE/VLM 推理，没有修改业务代码、原始冻结父包或派生目录。

## 代码与输入

- SSH 目标：`root@connect.bjb2.seetacloud.com:10578`。
- GPU：NVIDIA GeForce RTX 4090，24564 MiB；连接时显存占用为 0，数据盘剩余约 43 GB。
- 代码副本及验证目录：`/root/autodl-tmp/zerofoundry-validation/layout-check-sE4Slak7/`。
- 复制范围：当前 `runtime/drone_pipeline`、`common`、`core`、`deploy`、`wam_pipeline`、`wm_pipeline`、`tests`，以及候选导出、端到端编排和旧 WAM CLI。排除 Python 字节码缓存，不上传凭据或模型权重。
- 使用已有 `../venv/bin/python`；未覆盖远端原 `project/`。
- canonical 父包：`/root/autodl-tmp/zerofoundry-validation/video-only/published/review_58037ba553b3774badfa9de847ae129a`。
- annotate 派生：`/root/autodl-tmp/zerofoundry-validation/derived-output/derived/wam/wam_70dfb76e42c34f27e155f4a3`。

## 真实导出与一致性

生成包：`candidate_56c6015e90b3d8f0af32693a`。

远端路径：`/root/autodl-tmp/zerofoundry-validation/layout-check-sE4Slak7/output/candidate_bundles/candidate_56c6015e90b3d8f0af32693a/`。

本地副本：[候选数据包](../../datasets/candidate-bundle-validation-20261203/output/candidate_bundles/candidate_56c6015e90b3d8f0af32693a/)。

| 项目 | 实际结果 |
| --- | --- |
| 输入样本 / 原始视频 | 1 / 1 |
| 片段 / 映射 / 轨迹域 | 2 / 2 / 2 |
| WAM 窗口 | 427，原候选 427，无跳过 |
| 运动标签 | 3416 |
| VLA task / 目标观测 | 2 / 427（289 + 138） |
| Caption / instruction | 2 / 2 |
| 缺失项 | 0 |
| 独立验包 | passed=true；78 个文件、427 个窗口、427 个目标观测 |
| 重复导出 | 相同 bundle_id；created=false，复用成功 |
| 标签一致性 | 两个 NPZ 与上游逐字节一致，所有数组逐字段一致，保留 NaN |
| 标准轨迹 | 两个坐标域共 449 帧，c2w、intrinsics、源帧号及 PTS 与原派生几何数据逐项精确一致 |
| WAM 标签引用 | 逐窗口与原 NPZ 的全部匹配行精确对应，427/427 |
| VLA 目标 | 逐观测核对历史末帧、目标帧及 goal_camera 与 NPZ 一致 |
| 上游保护 | 导出前后父包及派生目录全部文件 SHA256 不变 |
| 训练状态 | training_eligible=false；training_release_created=false |
| 米制状态 | metric_ready=0/427；goal_meters 保持全 NaN |

原生尺度及模型估计属性保持不变。本次验证证明结构、复制和引用一致性，不证明真实物理精度、米制校准或训练收益。

机器可读证据：[real-validation.json](../../datasets/candidate-bundle-validation-20261203/real-validation.json)、[轨迹核对](../../datasets/candidate-bundle-validation-20261203/trajectory-validation.json)、[上游导出前哈希](../../datasets/candidate-bundle-validation-20261203/upstream-before.json)、[真实验证脚本](../../datasets/candidate-bundle-validation-20261203/real-check.py)。

## 测试与搬迁读取

远端本次执行结果：

- 新增候选包契约、导出、读取和编排测试：44 passed，16.68s。
- 旧 WAM 导出、navigation_goal、training_eligibility、video_only_wam_flow 回归：61 passed，12.68s。
- 合计 105 passed。本次没有重跑整个 runtime/tests，不沿用之前的全量结果作为本次全量证明。
- 初次验证副本缺少 `core`、`deploy` 及旧 CLI，补齐复制文件后重新执行并通过；没有为此修改业务实现。

日志：[新增测试](../../datasets/candidate-bundle-validation-20261203/candidate-tests.log)、[兼容性回归](../../datasets/candidate-bundle-validation-20261203/compatibility-tests.log)。

将完整候选包下载到本机，远端 `/root/autodl-tmp/zerofoundry-validation` 上游路径在本机不可访问；阻断 Python socket 的连接入口后执行候选 reader，结果如下：

- 再次独立验包通过，78 个文件、427 个窗口、427 个目标观测，errors=[]。
- 两个坐标域分别读取首尾窗口，共 4 个 WAM 窗口；每个窗口成功解码 4 个历史帧及 8 个未来帧。
- 通过 `load_candidate_task` 完整读取 2 个 VLA task，289 + 138 = 427 个观测，共解码 1708 帧；逐观测历史末帧等于目标锚点，每个观测取得对应目标标签。
- 两个旧正式训练 loader 均返回 `release_manifest_missing`，没有误接纳候选包。
- 两种候选 reader 均保持 `training_eligible=false`。

证据：[local-read-validation.json](../../datasets/candidate-bundle-validation-20261203/local-read-validation.json)、[离线读取脚本](../../datasets/candidate-bundle-validation-20261203/check_local_read.py)。

## 已复现的验包器缺口

对真实包的临时副本做修改，并同步更新索引在 manifest 中的哈希。原始包及下载的正常包均未修改。

1. WAM 一个窗口的标签引用从 8 行减少为 1 行，验包器仍返回 passed=true。缺少对行引用完整性、唯一性及未来标签覆盖关系的检查。
2. VLA 一个非首观测的 `goal_camera` 修改 100 个原生单位，并同步 JSON 中对应 goal，NPZ 保持原样，验包器仍返回 passed=true。缺少 JSON 目标数值与 NPZ 的交叉比较。

证据：[verifier-gaps.json](../../datasets/candidate-bundle-validation-20261203/verifier-gaps.json)、[复现脚本](../../datasets/candidate-bundle-validation-20261203/check_verifier_gaps.py)。

> 补充（2026-12-03）：上述两个缺口已在[候选数据包验包器语义校验修复](2026-12-03-candidate-bundle-verifier-hardening.md)中关闭，并有定向测试与真实包临时副本复验证据。本报告保留当时的原始验证事实与结论，不据此改写历史结果。

这两项属于验包器语义检查不足；本次正常导出的真实数据经额外逐项比较，没有出现这两类错误。当前请求为测试，未修改验包器代码。

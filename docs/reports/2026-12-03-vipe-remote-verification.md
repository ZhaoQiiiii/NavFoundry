# ViPE 远端验证报告（AutoDL RTX 4090）

- **日期**：2026-12-03
- **主机**：`root@connect.bjb2.seetacloud.com:10578`（AutoDL 容器 `autodl-container-3w0dtervqn-a6e06961`）
- **GPU**：NVIDIA GeForce RTX 4090 24GB
- **安装根**：`/root/autodl-tmp/zerofoundry-validation`
- **源码提交**：`d48641590f1431963d7b5363b7acf7dcbea6ab4d`
- **验收脚本**：`zerofoundry-cloud-verify.py`
- **结论**：✅ 通过（官方脚本输出 `{"ok": true}`）

## 环境

| 项目 | 值 |
|---|---|
| Python | 3.12（独立 venv） |
| torch | 2.8.0+cu128 |
| CUDA 扩展 | `vipe_ext.cpython-312-x86_64-linux-gnu.so`（`MAX_JOBS=4`, `TORCH_CUDA_ARCH_LIST=8.9`） |
| 权重 | 11 个文件，SHA256 全量校验通过（约 3.0GB） |
| 权重缓存 | `cache/torch`（`TORCH_HOME`）、`cache/hf`（`HF_HOME`） |
| 补充安装 | `opencv-python-headless==4.14.0.94`（项目硬编码检查该发行名） |
| 源码修改 | 无 |

## 验证步骤与结果

### 1. ViPE 官方 CLI（default 全流程）

- 输入：`smoke-60frames.mp4`（60 帧）
- 输出：`reports/vipe-smoke`，8 个产物（depth/pose/intrinsics/mask/rgb/info）
- 耗时：约 4m20s（含首次下载 UniDepth 1.42GB 与 Video-Depth-Anything 111MB）
- 结果：`INFO - Finished`

### 2. 项目入口 sanity（pose_only）

- 命令：`project/runtime/drone_pipeline/tasks/alignment/camera_pose_estimate/vipe_entry.py infer smoke-60frames.mp4 -p pose_only`
- 结果：`ok: true`，60 帧，22.93s，峰值显存 9,943 MiB
- 断言：`validate_pose` 通过、`inds == arange(60)`、pose/intrinsics 索引一致

### 3. 完整 video-only 工作流 + 验收

- 运行：`venv/bin/python zerofoundry-cloud-verify.py video-only`
- run_id：`7a4e16dc-7f10-4026-9f37-c55dec4d3807`
- 数据集版本：`review_58037ba553b3774badfa9de847ae129a`
- 样本数：1（15s / 448 帧）
- 总耗时：181.56s；峰值显存：12,617 MiB

| 阶段 | 结果 |
|---|---|
| register / quality / duplicates / analysis / source_pose / vipe | ✅ succeeded |
| qwen / semantic_gate / segments / publish | ✅ succeeded |

验收指标：

| 检查项 | 结果 |
|---|---|
| `full_plan_complete` | ✅ true |
| `cpu_processing_passed` / `deterministic_export` | ✅ true / true |
| lineage（live Marquez） | ✅ passed，10/10 阶段，pending 0 |
| qwen 调用/解析 | ✅ 2/2 called，2/2 parsed |
| vipe 尝试/有效 | ✅ 2/2 attempted，2/2 valid |
| 阶段顺序 | `align_annotate_segment_v2_passed` |
| `training_eligible` | false（demo 范围，符合预期） |

### 4. WAM 数据集派生

| 动作 | 结果 |
|---|---|
| build | ✅ `wam_85600c9bea3b8a71f9c0fa26`，valid_windows 427，valid_goals 427，valid_labels 3416，invalid_labels 0 |
| annotate | ✅ `wam_70dfb76e42c34f27e155f4a3`，`failed_tasks: []`，模型 `Qwen3.6-35B-A3B` |
| strict export | `ok: false`，`reasons: ["no_eligible_items"]`（4 个 profile 均无 eligible） |

> strict export 的 `no_eligible_items` 是 demo 验证的预期结果：`derivation.json` 明确
> `training_eligibility.verified = false`，receipt 同时记录
> `training_release_created: false`、`approval_fabricated: false`。这不是基础设施故障。

## 证据路径（远端）

- 验收 receipt：`reports/video-only.json`
- sanity receipt：`reports/sanity.json`
- 工作流日志：`logs/video-only-workflow.log`
- 发布产物：`video-only/published/review_58037ba553b3774badfa9de847ae129a`（18MB）
- 派生输出：`derived-output/derived/wam/`
- 状态文件：`.agent/reproduces/vipe/REPRODUCE_STATE.json`

## 复现命令

```bash
ssh -p 10578 root@connect.bjb2.seetacloud.com
cd /root/autodl-tmp/zerofoundry-validation
source /etc/network_turbo            # 仅首次下载权重时需要
export TORCH_HOME=$PWD/cache/torch HF_HOME=$PWD/cache/hf
export PYTHONPATH=$PWD/project/runtime:$PWD/project
set -a; . /root/.zerofoundry-model-key.env; set +a

venv/bin/python zerofoundry-cloud-verify.py sanity
venv/bin/python zerofoundry-cloud-verify.py video-only
```

## 注意事项

1. `PIPELINE_MODEL_API_KEY` 存放于远端 `/root/.zerofoundry-model-key.env`（权限 600）；
   验证完成后建议删除，或在退租时随实例销毁。
2. 本次验证覆盖「运行正确性与结构完整性」，**不评估语义准确性**（脚本口径：
   `runtime_and_structure_not_semantic_accuracy`）。
3. 首次运行通过 AutoDL `/etc/network_turbo` 下载 UniDepth 与 Video-Depth-Anything 权重；
   后续离线运行依赖已缓存的 `TORCH_HOME`/`HF_HOME`。

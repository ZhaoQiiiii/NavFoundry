# 标准候选数据包布局实施验收记录（2026-12-03）

> 后续状态：同日远端恢复可达，已使用当前代码副本补齐真实导出、标签/轨迹一致性、重复导出和跨机器搬迁读取验证，另复现两处验包器语义检查缺口。详见[真实产物验证补充报告](2026-12-03-dataset-bundle-remote-validation.md)。本文下方“远端不可用”保留为初次实施验收的历史记录。

- 计划：[2026-12-03-dataset-bundle-layout.md](../superpowers/plans/2026-12-03-dataset-bundle-layout.md)
- 设计契约：[2026-12-03-dataset-bundle-layout-design.md](../superpowers/specs/2026-12-03-dataset-bundle-layout-design.md)
- 分支 / HEAD：`feat/data-clean` / `5e47278`（按计划未新增 commit，改动保留未提交状态）
- 环境：Python 3.12.16（`.venv`）、ffmpeg/ffprobe 6.1.1、pytest 9.2.0

## 交付内容

| 文件 | 作用 |
| --- | --- |
| `runtime/drone_pipeline/schemas/candidate_bundle.schema.json` | candidate manifest 身份、父/派生摘要、索引入口与文件清单契约 |
| `runtime/drone_pipeline/tasks/conversion/dataset_export/candidate_bundle_contract.py` | schema 校验、包内相对路径约束、layout 常量 |
| `runtime/drone_pipeline/tasks/conversion/dataset_export/candidate_bundle.py` | 从冻结父包＋派生目录导出共享数据、用途索引、STATUS/provenance/path-mapping/报告 |
| `runtime/drone_pipeline/tasks/evaluation/manifest_validate/candidate_bundle.py` | 独立验包：文件哈希、索引引用、NPZ 行身份、帧映射与坐标域边界 |
| `runtime/drone_pipeline/tasks/conversion/dataset_export/candidate_reader.py` | 搬迁后离线只读解码 WAM/VLA；返回 `training_eligible=false` |
| `runtime/drone_pipeline/workflows/web_video_to_dataset/dataset_bundle.py` | 薄编排：Workflow.execute → build → 可选 annotate → export |
| `scripts/pipeline/run_video_dataset.py` | 推荐端到端 CLI |
| `scripts/pipeline/export_dataset_bundle.py` | 已有冻结结果的 `export` / `verify` CLI |
| `runtime/tests/test_candidate_bundle_contract.py` 等 4 个测试文件 | 契约、导出、验包/读取、编排/CLI |
| `runtime/handbook/DATASET_BUNDLE.md`、`VIDEO_ONLY_WAM.md`、`scripts/README.md`、`docs/PIPELINE.md` | 格式、命令、兼容边界 |
| `runtime/.../media_bundle.py`、`wam_dataset.py` | 提取共享源帧映射（`map_source_frames` 等），旧调用同步 |
| `runtime/tests/wam_fixtures.py` | 生成 production 同款 outputs 四件套；两镜头 fixture 拆成两个片段 |

## 测试结果

### 计划 Task 6 指定回归集

```bash
.venv/bin/python -m pytest -q \
  runtime/tests/test_candidate_bundle_contract.py \
  runtime/tests/test_candidate_bundle.py \
  runtime/tests/test_candidate_reader.py \
  runtime/tests/test_video_dataset_bundle.py \
  runtime/tests/test_wam_dataset_export.py \
  runtime/tests/test_navigation_goal.py \
  runtime/tests/test_training_eligibility.py \
  runtime/tests/test_video_only_wam_flow.py
# 105 passed（含最终审查新增回归）
```

### 全量套件

```bash
.venv/bin/python -m pytest -q runtime/tests
# 960 passed, 2 skipped, 48 warnings, 33 subtests passed in 592.51s (0:09:52)
# 退出码 0
```

完整输出保存在 `.superpowers/sdd/2026-12-03-dataset-bundle-layout/full-suite-final.log`
（git 忽略目录）。两个 skip 为既有的
`test_operator.py::test_with_real_data`（缺少 `/manifold-obs` 真实数据）和
`test_drone_lineage.py::test_real_ray_matches_serial`（未设置 `RUN_RAY_TEST=1`）。

### 静态检查

```bash
git diff --check
# clean（无输出，退出码 0）
```

### 本地 CLI 冒烟（测试 fixture，非真实 427 数据）

```bash
PYTHONPATH=runtime:. .venv/bin/python scripts/pipeline/export_dataset_bundle.py export \
  --review-dir /tmp/tmphrpq0vrz/parent/published/review_test \
  --derived-dir /tmp/tmphrpq0vrz/derived/derived/wam/wam_847967685c1b158dbb707e00 \
  --output-root /tmp/tmphrpq0vrz/candidates
# ok=true, created=false（同一代码/输入复用已有包）

PYTHONPATH=runtime:. .venv/bin/python scripts/pipeline/export_dataset_bundle.py verify \
  --bundle-dir /tmp/tmphrpq0vrz/candidates/candidate_bundles/candidate_70517986f347df2fa6e7f626
# passed=true, checked_files=25, checked_windows=9, checked_observations=9
```

该 fixture 的计数为 9 个窗口 / 72 条运动标签 / 9 个目标；它只验证格式、引用和
复制/生成哈希语义，**不代表**真实 canonical 数据的 427 / 3416 / 427 数值。

## 真实验收（远端）

计划要求读取远端 canonical 父包
`/root/autodl-tmp/zerofoundry-validation/video-only/published/review_58037ba553b3774badfa9de847ae129a`
与 annotate 派生 `.../derived/wam/wam_70dfb76e42c34f27e155f4a3`。

本次尝试：

```bash
ssh -o BatchMode=yes -o ConnectTimeout=8 -p 10578 root@connect.bjb2.seetacloud.com \
  'ls -la /root/autodl-tmp/zerofoundry-validation'
# ssh: connect to host connect.bjb2.seetacloud.com port 10578: Connection refused
```

结论：远端实例已关闭或不可达，未执行真实导出/验包。本地
`datasets/vipe-remote-demo-20261203` 是按展示结构重排的参考包（`dataset/wam`、
`dataset/vla` 分目录，缺少根级 `dataset_manifest.json` + `samples.jsonl`），不是
canonical 父包＋派生输入，不能冒充本次真实导出验收通过。

因此：

- 427 个窗口、3416 条运动标签、427 个目标的数值一致性 **未验证**；
- 未重新推理、未租卡、未开机；
- 父包/派生真实哈希未变、`training_eligibility` 仍未验证、正式训练发布未创建，
  这些是代码路径上的保证（测试覆盖），但真实产物层面的核对因远端不可用未执行。

## 最终整支审查与修复（2026-12-03）

审查由独立上下文的 reviewer 完成（因计划禁止未授权 commit，使用工作树包而非 commit range）。
确认 1 个 Critical、5 个 Important，已在一个修复批次内按 TDD 修复；Minor 项记录在 SDD ledger
的 Deferred minors。

| 级别 | 问题 | 修复 | 回归测试 |
| --- | --- | --- | --- |
| Critical | verifier 用每个 segment 的范围检查共享坐标域轨迹，source_pose 一个域覆盖多窗口时包 complete 但不可验包/读取 | 轨迹按路径分组，用 `coordinate_frame.frame_range` 检查；segment 范围必须落在域范围内 | `test_shared_coordinate_domain_across_windows_verifies_and_reads` |
| Important | exporter 在 rename 前未运行独立验包 | staging 写入 manifest 后、rename 前调用 `verify_candidate_bundle(staging)` | `test_exporter_runs_independent_verification_before_freeze` |
| Important | 已有目标复用只验文件哈希，未绑定本次输入 | 复用前比较 `bundle_id`、父/派生 SHA 并运行完整验包 | `test_reuse_rejects_package_from_other_inputs`、`test_reuse_rejects_semantically_tampered_package` |
| Important | verifier 不绑定 manifest 身份/计数，伪造 manifest 可通过 | 校验父/派生 manifest 字节 SHA、重算 `bundle_id`、校验 exporter code digest 与 counts | `test_verifier_rejects_forged_manifest_identity` |
| Important | 坐标域声明未进入候选包 | segments 行写入 `coordinate_frame`（坐标轴/内参单位/来源/尺度/帧范围/缺项）；`geometry_checks.json` 按字节复制到 `metadata/provenance/`；内参单位未知时保留 null 并记录 missing，不拒绝导出 | `test_segment_declares_coordinate_frame_and_keeps_geometry_evidence`、`test_unknown_intrinsics_units_are_declared_not_rejected` |
| Important | 抽取的 `media_bundle.py` 不在派生/候选代码身份中 | 加入 `wam_dataset._code_identity` 与 exporter `CODE_FILES`，code_files 排序后取 digest | `test_exporter_and_derivation_identities_include_shared_mapping` |

## 兼容性

- `build_wam_dataset.py` 的 build / annotate / export 三种 action 语义未变；
  `--action export --require-eligible` 仍是严格训练发布路径。
- `publication.py`、`training_eligibility.py`、Web 审核页面和旧正式训练 loader 未修改。
- 旧 loader 仍要求发布根目录的 `manifest.json`，对 candidate 包返回
  `release_manifest_missing`（测试覆盖）。
- 测试中父包与派生 manifest 哈希在导出前后不变；候选包
  `training_release_created=false`、`training_eligible=false`。

## 改动文件

新增：

- `runtime/drone_pipeline/schemas/candidate_bundle.schema.json`
- `runtime/drone_pipeline/tasks/conversion/dataset_export/candidate_bundle_contract.py`
- `runtime/drone_pipeline/tasks/conversion/dataset_export/candidate_bundle.py`
- `runtime/drone_pipeline/tasks/evaluation/manifest_validate/candidate_bundle.py`
- `runtime/drone_pipeline/tasks/conversion/dataset_export/candidate_reader.py`
- `runtime/drone_pipeline/workflows/web_video_to_dataset/dataset_bundle.py`
- `scripts/pipeline/export_dataset_bundle.py`
- `scripts/pipeline/run_video_dataset.py`
- `runtime/tests/test_candidate_bundle_contract.py`
- `runtime/tests/test_candidate_bundle.py`
- `runtime/tests/test_candidate_reader.py`
- `runtime/tests/test_video_dataset_bundle.py`
- `runtime/handbook/DATASET_BUNDLE.md`

修改（其中 `wam_dataset.py`、`wam_fixtures.py`、`VIDEO_ONLY_WAM.md` 在本计划开始前已是未跟踪文件，本次在既有内容上追加）：

- `runtime/drone_pipeline/tasks/conversion/dataset_export/media_bundle.py`
- `runtime/drone_pipeline/tasks/conversion/dataset_export/wam_dataset.py`
- `runtime/tests/wam_fixtures.py`
- `runtime/handbook/VIDEO_ONLY_WAM.md`
- `scripts/README.md`
- `docs/PIPELINE.md`

## 决策记录（详见 SDD ledger）

- schema 以 manifest 为唯一权威契约；STATUS/索引行由写入器与独立验包器约束。
- register artifact 同时接受 `<artifact_dir>/video.mp4` 与 `<artifact_dir>/*/video.mp4`；父/派生 manifest 允许复制自身（它们不列入自己的 `files`）。
- 把 `_map_frames` / `_mapping_rows` / `_segments_by_sample` 提取到 `media_bundle.py`，并同步 `wam_dataset` 调用。
- 候选 reader 本地实现相同的 PTS 映射解码语义，不依赖旧 loader 私有函数。
- 编排检查 `cpu_processing_passed`、`blocked_stages`、`model_verification.passed`，不以 `full_plan_complete`/lineage 为门禁（候选导出不要求 Marquez）。
- 远端不可用，真实验收记为不可用而非通过。

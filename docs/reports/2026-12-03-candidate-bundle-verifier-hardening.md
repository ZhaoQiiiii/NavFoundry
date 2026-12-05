# 候选数据包验包器语义校验修复（2026-12-03）

本次修复两个已复现的验包器缺口：索引与清单哈希同步更新后，WAM 标签行引用被缩减、
VLA 目标值与 NPZ 不一致仍能通过验包。修复只发生在公共验包器及其测试，未修改候选
schema、输出布局、包 ID、exporter、reader、人工审核或训练准入。原始真实包、上游
manifest、历史验证结果均未修改，也没有 commit/push。

## 修复内容

- WAM：按 NPZ `window_id` 预建行号映射；`labels.row_indices` 必须是完整、无重复、同序的
  整数行号列表，窗口 anchor 等于历史末帧，`endpoint_frame_index` 等于未来末帧，标签行
  anchor 等于索引 anchor，未来端点按行顺序与 `future_frame_indices` 一一对应。窗口长度
  继续取自派生配置，不写死 4/8。
- VLA：每个观测的目标行必须完整对应 NPZ 中同 task、sample、anchor 的有效目标行，不得
  重复或引用无效行；补充 `sample_id`、`goal_frame_index`、`units`、`metric_ready`、
  `valid`、`scale_status`、`scale_domain_id` 的精确比较，以及 `goal_camera` /
  `goal_meters` / `goal_body` 的有限向量与 `rtol=atol=1e-9` 数值比较。native 缺失只允许
  JSON `null` 对应 NPZ 三元素全 NaN；部分 NaN、Inf、缺字段、非 `(3,)` 向量均拒绝。
  `task.goals` 必须与观测目标逐项一致，原顶层 `goal` 等于首观测目标的检查保留。
- 数组缺少本次比较必需字段、行长度不一致或向量形状错误时返回 `passed=false` 和错误
  原因，不补默认值；遇到已报告的结构错误时跳过相关逐行比较，避免异常。
- `verify_candidate_bundle(bundle_root) -> dict` 的参数与返回字段不变；reader 仍在验包
  失败时抛出 `candidate_bundle_verification_failed`，verify CLI 仍以非零状态退出。

## 修复前失败（新增测试的真实输出）

- `.venv/bin/python -m pytest -q runtime/tests/test_candidate_reader.py -k 'motion_rows or motion_anchor or configured_window'`：
  4 failed, 1 passed。少第一行、漏最后一行、重复一行保持数量、anchor 改为另一历史帧四类
  修改均返回 `passed=true`；合法的 history=2 / future=3 派生包已通过。
- `.venv/bin/python -m pytest -q runtime/tests/test_candidate_reader.py -k 'goal_value or goal_rows or native_null or malformed_goal'`：
  10 failed。目标字段篡改、重复/无效目标行、task.goals-only 修改、metric/body 篡改、
  NPZ 缺字段/长度不一致/错误向量形状/部分 NaN/Inf 等用例均返回 `passed=true` 或未拒绝。

修复后上述两个定向命令分别为 5 passed 与 10 passed；完整
`runtime/tests/test_candidate_reader.py` 在最终审查修复后为 22 passed。

### 最终审查修复

最终审查发现：畸形 NPZ 标量数组（字符串帧号、浮点 NaN、0 维 `window_id`）会让验包器在
`int()`/`len()` 处抛出异常，而不是按契约返回 `passed=false`；reader 会抛出原始
`ValueError` 而非 `candidate_bundle_verification_failed`，CLI 会以错误 JSON/状态 2
退出。修复方式：校验 `window_id` 为字符串、`anchor_frame_index`/`future_frame_index`/
`goal_frame_index` 为整数 dtype 且为一维；不满足时报告 `motion_labels_field_invalid` /
`goal_labels_field_invalid` 并跳过相关比较。新增
`test_verifier_reports_invalid_scalar_label_arrays` 先观察异常（RED），修复后通过
（GREEN）；reader 对同一错误包改为抛出文档约定的 `candidate_bundle_verification_failed`。
修复后 8 文件回归 123 passed，真实包验包仍为 `passed=true`。完整 `runtime/tests`
最终为 978 passed、2 skipped、33 subtests passed（598.84s）。

## 回归、真实包与缺口复验

- 计划指定回归（8 个测试文件，含契约、导出、reader、编排、导航目标、训练准入、
  video-only WAM 流程）：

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
  ```

  本次实际结果：修复前 122 passed in 26.62s；最终审查修复后 123 passed in 22.11s。
  新增 reader/CLI 入口保护测试 2 passed。

- 本地真实包
  `datasets/candidate-bundle-validation-20261203/output/candidate_bundles/candidate_56c6015e90b3d8f0af32693a`
  执行：

  ```bash
  PYTHONPATH=runtime:. .venv/bin/python scripts/pipeline/export_dataset_bundle.py verify \
    --bundle-dir datasets/candidate-bundle-validation-20261203/output/candidate_bundles/candidate_56c6015e90b3d8f0af32693a
  ```

  结果：`passed=true`，`checked_files=78`、`checked_windows=427`、
  `checked_observations=427`、`errors=[]`。执行前后对包内 79 个磁盘文件（含
  `dataset/manifest.json`）逐一比较 SHA256，完全一致，原包无需重建。

- 在真实包的临时副本上按原缺口方式修改并同步更新索引清单哈希：

  1. WAM 首窗口标签引用缩减为 1 行：`passed=false`，错误
     `label_rows_incomplete: wam_1859faae913fe300`（另有
     `label_future_coverage_mismatch: wam_1859faae913fe300`）。
  2. VLA 非首观测 `goal_camera` 增加 100 并同步 `task.goals`：`passed=false`，错误
     `goal_value_mismatch: task_3de0a3be8c964ee04fa4@4: goal_camera`。

  复验脚本只写入本计划工作区，未运行或覆盖历史 `check_verifier_gaps.py`/`verifier-gaps.json`；
  复验后再次比对真实包 SHA256，仍完全一致。

- 真实包抽样读取：两个坐标域各取首尾 WAM 窗口（共 4 个），每个窗口解码 4 个历史帧、
  8 个未来帧和 8 条标签，标签 anchor/未来端点与索引一致；两个 VLA task 各取首尾观测
  （共 4 个），每个观测解码 4 个历史帧，历史末帧等于 anchor，目标行与 JSON 的 task、
  sample、anchor、目标帧、尺度声明及 `goal_camera`/`goal_meters`/`goal_body` 一致。
  未重新解码全部 427 个观测；此前全量搬迁读取证据仍见历史报告。

## 仍未验证

- 本次未连接远端、未使用 GPU、未重新运行 ViPE/VLM 推理，也未重新导出真实包；只验证了
  本地已有的真实包副本。
- 本次不证明物理精度、米制校准或训练收益；`metric_ready=0/427`、`goal_meters` 全 NaN
  的真实包状态保持不变。
- 未重新执行原候选布局计划，也未修改 exporter、schema、候选 reader、模型流程、人工审核
  或训练准入；合法历史包不需要重新导出或修改包 ID。

## 证据文件

- 修复前失败：`task-1-red.log`、`task-2-red.log`（计划工作区）。
- 修复后完整 reader 测试：`task-1-full.log`、`task-2-full.log`、`task-3-entry.log`。
- 回归：`task-3-regression.log`。
- 真实包验包与哈希：`real-verify.json`、`real-bundle-before.sha256`、
  `real-bundle-after.sha256`。
- 缺口复验：`verifier-gap-recheck.json`、`recheck_verifier_gaps.py`。
- 最终审查修复：`final-fix-red.log`、`final-fix-green.log`、`final-fix-reader.log`、
  `final-fix-regression.log`、`final-fix-real-verify.json`、`final-fix-full-suite.log`。
- `git diff --check` 退出码 0；本计划改动路径仅为 verifier、两个测试文件、handbook 与
  两份报告（均为既有未跟踪文件或新增报告），未触碰 exporter、schema、reader、模型、
  审核或训练准入。工作区仍保留未提交状态，未执行 add/commit/push。
- 抽样读取：`real-sample-read.json`、`real_sample_read.py`。

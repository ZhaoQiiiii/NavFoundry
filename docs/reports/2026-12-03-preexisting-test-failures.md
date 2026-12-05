# 既有测试失败调查报告（2026-12-03）

## 摘要

对 `runtime/tests` 全量运行得到的 **14 个失败** 做了只读调查。全部失败都能在 `HEAD`（`5e47278`）的干净归档中复现，与本次“仅视频输入 / WAM / VLA”改动无关。失败分为四类：

| 类别 | 数量 | 根因 | 与本改动关系 |
| --- | --- | --- | --- |
| WAM `data_filter` 配置相对路径 | 9 | 测试从仓库根目录运行，相对路径解析到不存在的 `wam_pipeline/...`；从 `runtime/` 运行即通过 | 无关 |
| 缺少 `/manifold-obs` 外部数据 | 3 | 测试硬编码的本地数据集路径不存在，且未 skip | 无关 |
| `urllib` 走本地 HTTP 代理 | 1 | `http_proxy=127.0.0.1:7890` 拦截 loopback 请求，代理返回 502；`no_proxy` 下通过 | 无关 |
| `common.logger` 模块别名断言 | 1 | `common/logger.py` 别名到 `common.utils.logger`，函数 `__module__` 不是 `common.logger` | 无关 |

**结论：** 本次改动没有引入这 14 个失败；计划 Task 7 指定的 168 项回归测试全部通过。建议按类别单独修复（见第 7 节）。

> **修复状态（2026-12-03）：** 本文第 1–9 节保留修复前的调查与历史结果；四类问题的修复、验收命令和实际结果见第 10 节。第 2 节的失败清单不再代表当前工作区状态。

## 1. 调查环境与方法

- 仓库：`/home/wzq/workspace/ZeroFoundry`
- 分支：`feat/data-clean`；本次实现改动未提交（24 个文件）
- Python：`.venv/bin/python`（Python 3.12.16）
- 全量命令：在仓库根目录执行 `.venv/bin/pytest -q runtime/tests`
- 环境代理：`http_proxy=http://127.0.0.1:7890`、`https_proxy=http://127.0.0.1:7890`（未设置 loopback 的 `no_proxy`）
- 对照：`git archive HEAD | tar -x -C /tmp/zf-head`，用 `PYTHONPATH=/tmp/zf-head/runtime:/tmp/zf-head` 在干净归档中复现相同的失败。

## 2. 全量结果

```
907 tests collected
891 passed, 14 failed, 2 skipped, 33 subtests passed in 587.91s
```

失败清单：

1. `runtime/tests/test_background_studio.py::StudioTests::test_lan_host_origin_preview_upload_and_queue`
2. `runtime/tests/test_operator.py::test_run_with_workers`
3. `runtime/tests/test_workflow.py::test_workflow_runs_with_real_data`
4. `runtime/tests/test_workflow.py::test_workflow_with_bad_paths`
5. `runtime/tests/wam/test_common_imports.py::test_import_surface`
6. `runtime/tests/wam/test_df_configs.py::test_config_loads_and_validates[agilex.yaml]`
7. `runtime/tests/wam/test_df_configs.py::test_config_loads_and_validates[umi.yaml]`
8. `runtime/tests/wam/test_df_configs.py::test_config_loads_and_validates[ti5.yaml]`
9. `runtime/tests/wam/test_df_configs.py::test_config_loads_and_validates[ubt.yaml]`
10. `runtime/tests/wam/test_df_configs.py::test_agilex_qpos_values`
11. `runtime/tests/wam/test_df_configs.py::test_agilex_checks_actions_and_observations`
12. `runtime/tests/wam/test_df_configs.py::test_agilex_non_qpos_unbounded`
13. `runtime/tests/wam/test_df_configs.py::test_umi_inf_placeholder`
14. `runtime/tests/wam/test_df_configs.py::test_ubt_obs_gripper_pos_bounded`

## 3. 逐类根因

### 3.1 WAM `data_filter` 配置相对路径（9 个失败）

**位置：** `runtime/tests/wam/test_df_configs.py:8`

```python
CONFIG_DIR = Path("wam_pipeline/tasks/acquisition/data_filter/configs")
```

**实际文件：** `runtime/wam_pipeline/tasks/acquisition/data_filter/configs/{agilex,umi,ti5,ubt}.yaml`

**现象：** 从仓库根目录运行测试时，cwd 为仓库根，`Path("wam_pipeline/...")` 指向不存在的路径；`load_filter_config` 的 `open(path)` 抛 `FileNotFoundError`。测试没有任何 `chdir` 或 `CONFIG_DIR` 修正。

**证据：**

```bash
# 仓库根目录（失败）
.venv/bin/pytest -q runtime/tests/wam/test_df_configs.py

# runtime/ 作为 cwd（通过）
cd runtime && ../.venv/bin/pytest -q tests/wam/test_df_configs.py
# 9 passed
```

**判断：** 测试的 cwd 契约问题，不是 `load_filter_config` 的代码缺陷。`load_filter_config` 接受调用方给出的路径，没有隐含根目录。

**建议修复（未实施）：**

- 把 `CONFIG_DIR` 改为基于文件位置：
  ```python
  CONFIG_DIR = Path(__file__).resolve().parents[2] / "wam_pipeline/tasks/acquisition/data_filter/configs"
  ```
  （`parents[0]=wam`、`[1]=tests`、`[2]=runtime`），或
- 在 `runtime/tests/wam/conftest.py` 中统一把 cwd 临时切到 `runtime/`，或
- 在测试文档中明确规定 WAM 测试必须从 `runtime/` 运行。

**优先级：** P1。修复成本低，能一次消除 9 个失败。

### 3.2 缺少 `/manifold-obs` 外部数据（3 个失败）

**位置：**

- `runtime/tests/test_workflow.py:18`
- `runtime/tests/test_operator.py:14`

```python
DEFAULT_INPUT_PATH = Path("/manifold-obs/world_model_data/self_built/UE/test/teat.json")
```

**现象：** `DataLoader(DEFAULT_INPUT_PATH).fetch_all()` 在 `/manifold-obs` 不存在时抛出：

```
FileNotFoundError: Source not found or not a file:
/manifold-obs/world_model_data/self_built/UE/test/teat.json
```

相关测试没有 `skipif`，也没有从仓库内 fixture 读取数据。仓库内找不到 `teat.json`：

```bash
find . -name 'teat.json' -not -path './.git/*'   # 无输出
ls -ld /manifold-obs                              # No such file or directory
```

同一路径还被 `test_caption.py`、`test_base_task.py`、`test_base_workflow.py` 引用；它们本次通过，是因为未实际读取该文件，但这仍是潜在的环境耦合。

**建议修复（未实施）：**

- 在模块级加入：
  ```python
  pytestmark = pytest.mark.skipif(
      not DEFAULT_INPUT_PATH.exists(),
      reason="requires local /manifold-obs fixture data",
  )
  ```
- 或提供仓库内的小型 fixture（例如 100 条合成 `teat.json`），让 `test_workflow`/`test_operator` 不依赖外部主机数据；
- 或引入环境变量覆盖（如 `ZERO_FOUNDRY_TEST_DATA`）并在 CI 中注明。

**优先级：** P2。需要决定“真实数据测试”是否应进入默认全量套件。

### 3.3 `urllib` 走本地代理导致 502（1 个失败）

**位置：** `runtime/tests/test_background_studio.py:95`

```python
with self.assertRaises(HTTPError) as e:
    urlopen(Request(base + '/api/preview', data=b'{}', headers=wrong))
self.assertEqual(e.exception.code, 403)
```

**现象：** 期望 403，实际 502。本机设置了 `http_proxy=http://127.0.0.1:7890`；`urllib.request.urlopen` 默认读取 `*_proxy` 环境变量，把发往 `127.0.0.1` 的请求交给本地代理。代理对测试中伪造的 `Host`（`evil.test`、`192.168.71.182`）返回 502，请求没有到达 `Handler`，所以 403 逻辑没有被执行。

**证据：**

```bash
# 带代理环境（失败）
.venv/bin/pytest -q runtime/tests/test_background_studio.py::StudioTests::test_lan_host_origin_preview_upload_and_queue
# AssertionError: 502 != 403

# 绕过代理（通过）
env no_proxy='*' NO_PROXY='*' .venv/bin/pytest -q \
  runtime/tests/test_background_studio.py::StudioTests::test_lan_host_origin_preview_upload_and_queue
# 1 passed
```

**判断：** 测试环境问题，不是 `web/backend/background_studio.py` 的鉴权缺陷。用 `no_proxy` 绕过代理后，请求到达 handler 并返回预期的 403。

**建议修复（未实施）：**

- 测试内部使用显式 opener：
  ```python
  opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
  opener.open(request)
  ```
- 或在运行测试时设置 `no_proxy=127.0.0.1,localhost`；在 README/CI 中注明 loopback 测试必须绕过代理。
- 不建议在业务 handler 中为测试修改鉴权逻辑。

**优先级：** P3。主要是测试运行说明/测试工具问题。

### 3.4 `common.logger` 模块别名断言（1 个失败）

**位置：** `runtime/tests/wam/test_common_imports.py:16`

```python
assert get_logger.__module__ == "common.logger"
```

**实际：**

```
assert 'common.utils.logger' == 'common.logger'
```

**原因：** `runtime/common/logger.py` 是一个模块别名：

```python
import sys
from importlib import import_module
sys.modules[__name__] = import_module("common.utils.logger")
```

`from common.logger import get_logger` 得到的函数对象定义在 `common.utils.logger`，其 `__module__` 自然是 `common.utils.logger`；模块别名不会改写函数属性。测试期望的是“导入路径”，实际检查的是“定义模块”。

**证据：** `HEAD` 干净归档同样失败，证明不是本次改动引入。`runtime/common/__init__.py` 也直接 `from common.utils.logger import ...`，说明当前真实契约是 `common.utils.logger`。

**建议修复（未实施）：**

- 把断言改为 `common.utils.logger`，并注释说明 `common.logger` 是兼容别名；或
- 如果对外契约必须是 `common.logger`，在 `common/logger.py` 中显式包装并设置 `__module__`（不推荐，容易再次漂移）。

**优先级：** P3。一个断言即可修复，但需要确认期望的公开契约。

## 4. HEAD 对照验证

为排除本次未提交改动的影响，在干净 `HEAD` 归档上复现（以下为修复前的历史结果）。

> **复现命令修订（2026-12-03）：** `git archive` 不包含 `.venv`。在归档目录中使用仓库现有的绝对路径解释器 `/home/wzq/workspace/ZeroFoundry/.venv/bin/python`，并把 `PYTHONPATH` 指向归档的 `runtime` 与仓库根。使用 `mktemp -d` 新建唯一临时目录，不复用或删除既有的 `/tmp/zf-head`。

```bash
ARCHIVE=$(mktemp -d /tmp/zf-head-XXXXXX)
git archive 5e47278 | tar -x -C "$ARCHIVE"
cd "$ARCHIVE"

PYTHONPATH="$ARCHIVE/runtime:$ARCHIVE" \
  /home/wzq/workspace/ZeroFoundry/.venv/bin/python -m pytest -q \
  runtime/tests/wam/test_common_imports.py
# 1 failed: 'common.utils.logger' == 'common.logger'

PYTHONPATH="$ARCHIVE/runtime:$ARCHIVE" \
  /home/wzq/workspace/ZeroFoundry/.venv/bin/python -m pytest -q \
  runtime/tests/wam/test_df_configs.py
# 9 failed（相对路径 FileNotFoundError）

cd "$ARCHIVE/runtime"
PYTHONPATH="$ARCHIVE/runtime:$ARCHIVE" \
  /home/wzq/workspace/ZeroFoundry/.venv/bin/python -m pytest -q \
  tests/wam/test_df_configs.py
# 9 passed

cd "$ARCHIVE"
PYTHONPATH="$ARCHIVE/runtime:$ARCHIVE" \
  /home/wzq/workspace/ZeroFoundry/.venv/bin/python -m pytest -q \
  runtime/tests/test_workflow.py::test_workflow_with_bad_paths
# FileNotFoundError: /manifold-obs/world_model_data/self_built/UE/test/teat.json

PYTHONPATH="$ARCHIVE/runtime:$ARCHIVE" \
  /home/wzq/workspace/ZeroFoundry/.venv/bin/python -c "import common; print(common.__file__)"
# <archive>/runtime/common/__init__.py
```

**结论：** 14 个失败在 `HEAD` 上全部可复现；它们属于测试环境/测试契约问题，不是本次改动的回归。旧结果保留为历史记录，修复后的验收见第 10 节。

## 5. 与本次改动的关系

本次未提交改动共 24 个文件，仅涉及：

- 新增视频输入、几何/运动/窗口、导航目标、训练准入、WAM/VLA 派生、benchmark 的模块、测试、示例配置和文档；
- 修改 `docs/PIPELINE.md`、`scripts/README.md`。

失败测试所依赖的 `runtime/wam_pipeline`、`runtime/wm_pipeline`、`web/backend/background_studio.py`、`runtime/common/logger.py` 及其测试均未被修改（`git status` 无对应条目）。计划 Task 7 指定的 16 个测试文件共 **168 passed**，不受这些既有失败影响。

## 6. 影响评估

- **对本次交付：** 这些既有失败不是本次算法改动的回归证据；它们也不能证明新算法模块的正确性或效果。计划验收要求的回归集通过。
- **对 CI/其他开发者：** 从仓库根目录运行全量套件会稳定出现这 14 个失败；从 `runtime/` 运行可消除 9 个 WAM 配置失败，设置 `no_proxy` 可消除 1 个代理失败，另外 4 个需要数据/契约决策。
- **风险：** 若把全量套件设为合并闸门，这 14 个失败会持续造成噪声；建议按类别修复或显式 skip。

## 7. 建议修复方案（按优先级，均未实施）

| 优先级 | 改动 | 预计影响 |
| --- | --- | --- |
| P1 | `runtime/tests/wam/test_df_configs.py` 的 `CONFIG_DIR` 改为基于 `__file__` 的绝对路径（或在 wam conftest 中切 cwd） | 消除 9 个失败 |
| P2 | `test_workflow.py` / `test_operator.py` 对 `/manifold-obs` 数据加 `skipif`，或提供仓库内 100 条合成 fixture | 消除 3 个失败；需产品决策 |
| P3 | 后台换景测试使用 `ProxyHandler({})` 的 opener，或文档要求 loopback 测试设置 `no_proxy` | 消除 1 个代理失败 |
| P3 | `test_common_imports.py` 断言改为 `common.utils.logger`（或明确 `common.logger` 公开契约） | 消除 1 个断言失败 |

修复时建议逐类补回归测试/说明，并保持本次 WAM/VLA 代码不变。

## 8. 复现命令汇总

```bash
cd /home/wzq/workspace/ZeroFoundry

# 全量（仓库根目录，当前环境会得到 891 passed / 14 failed）
.venv/bin/pytest -q runtime/tests

# 9 个 WAM 配置失败：从 runtime/ 运行即通过
cd runtime && ../.venv/bin/pytest -q tests/wam/test_df_configs.py

# 1 个代理失败：no_proxy 下通过
cd /home/wzq/workspace/ZeroFoundry
env no_proxy='*' NO_PROXY='*' .venv/bin/pytest -q \
  runtime/tests/test_background_studio.py::StudioTests::test_lan_host_origin_preview_upload_and_queue

# 3 个外部数据失败：路径不存在即失败
ls -ld /manifold-obs

# 1 个 logger 断言失败
.venv/bin/pytest -q runtime/tests/wam/test_common_imports.py --tb=long
```

## 9. 调查边界

- 调查阶段只做只读调查和文档记录；没有修改 `runtime/wam_pipeline`、`runtime/wm_pipeline`、`web/backend`、`runtime/common`。
- `/tmp/zf-head` 是 `git archive` 的临时归档，不在仓库内，不构成对工作区的修改。
- 未执行真实模型推理、GPU 任务或外部数据下载。
- 2026-12-03 修复阶段按第 10 节修改了六个文件（五个测试文件与本文），未改动生产代码。

## 10. 修复实施与验收（2026-12-03）

### 10.1 改动文件

| 文件 | 改动 |
| --- | --- |
| `runtime/tests/wam/test_df_configs.py` | `CONFIG_DIR` 改为基于 `__file__` 的绝对路径；新增任意 cwd 的路径回归测试 |
| `runtime/tests/test_workflow.py` | 两个普通流程测试改用 `MockData.items(100)` 本地合成 JSON；成功测试更名为 `test_workflow_runs_with_synthetic_data`；删除仅旧用法使用的 helper 与 `DEFAULT_INPUT_PATH` |
| `runtime/tests/test_operator.py` | worker 测试改用本地 64×48、3 帧、24 FPS MP4；新增逐条交付和 bookkeeping 内容检查；删除旧 helper |
| `runtime/tests/test_background_studio.py` | 该用例在测试内注入无效代理并用 `ProxyHandler({})` opener 发请求；保留 403、上传和入队断言 |
| `runtime/tests/wam/test_common_imports.py` | 用对象身份断言替代易变的模块字符串；新增 logger 行为测试 |
| `docs/reports/2026-12-03-preexisting-test-failures.md` | 修订归档复现命令并追加本节 |

生产代码（`runtime/wam_pipeline`、`runtime/wm_pipeline`、`runtime/common`、`web/backend`）未修改。

### 10.2 逐类前后结果

| 类别 | 修复前 | 修复后 |
| --- | --- | --- |
| WAM 配置路径（9） | 仓库根 9 failed（相对路径 `FileNotFoundError`） | 仓库根 10 passed；`runtime/` 10 passed |
| 外部数据依赖（3） | 3 failed（缺少 `/manifold-obs/.../teat.json`） | `test_workflow.py` + `test_operator.py`：13 passed, 1 skipped |
| 代理（1） | 502 != 403 | 该用例 1 passed；`test_background_studio.py` 17 passed, 7 subtests passed |
| logger（1） | `'common.utils.logger' != 'common.logger'` | `test_common_imports.py` 2 passed；`runtime/tests/wam` 138 passed |

本类别运行中的唯一 skip 是 `test_operator.py::test_with_real_data`，原因仍是本机不存在 `/manifold-obs/world_model_data/self_built/UE/test/teat.json`；该真实数据测试按要求保留。全量套件的两个 skip 见 10.4。

### 10.3 验收命令与结果

环境：`HEAD 5e47278`，Python 3.12.16，pytest 9.2.0，`http_proxy`/`https_proxy=http://127.0.0.1:7890`（未设置 `no_proxy`）。

五个修改过的测试文件：

```bash
.venv/bin/python -m pytest -q \
  runtime/tests/wam/test_df_configs.py \
  runtime/tests/test_workflow.py \
  runtime/tests/test_operator.py \
  runtime/tests/test_background_studio.py \
  runtime/tests/wam/test_common_imports.py
# 42 passed, 1 skipped, 7 subtests passed（退出码 0）
```

全量套件：

```bash
.venv/bin/python -m pytest -q runtime/tests
# 907 passed, 2 skipped, 33 subtests passed in 577.44s（退出码 0）
```

修复前为 891 passed / 14 failed / 2 skipped；本轮 14 个失败全部消除，新增的 2 个回归测试也计入通过数。上轮新增的 WAM/VLA 测试文件在同一全量运行中收集并通过。完整输出保存在 `.superpowers/sdd/2026-12-03-preexisting-test-fixes/full-suite.log`（git 忽略目录）。

### 10.4 剩余失败与 skip

- 失败：无（全量退出码 0）；未观察到本次引入或既有的其他失败。
- Skip 1：`runtime/tests/test_operator.py::test_with_real_data` — 本机不存在 `/manifold-obs/world_model_data/self_built/UE/test/teat.json`，保留真实数据集成测试的显式 skip。
- Skip 2：`runtime/tests/test_drone_lineage.py::test_real_ray_matches_serial` — 仅当 `RUN_RAY_TEST=1` 时运行，本轮未设置。
- 普通测试已不再依赖 `/manifold-obs`。代理依赖已从本计划的 `test_lan_host_origin_preview_upload_and_queue` 移除；同文件的 `test_http_write_origin_guard_and_preview_does_not_generate` 仍使用环境 `urlopen`，在记录环境中通过，但外部代理不可用时仍会失败。该用例不在本计划 Task 3 的修改范围内，本报告不把它计入已修复项。

### 10.5 未评测项

以下项目本轮没有材料，状态为 `not_evaluated`；单元测试结果不能替代：

- 真实 ViPE 推理与真实视频几何精度；
- 导航指令—目标质量；
- planner 效果；
- 训练收益。

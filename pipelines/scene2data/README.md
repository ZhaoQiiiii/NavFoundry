# scene2data — 场景数据采集模块

独立于视频清洗流程的场景数据采集模块。自带 `scripts/`、`tools/`、`configs/`、`vendor/` 和测试，运行环境不与 `pipelines/video2data/` 共享。

## 来源

- 上游采集仓库提交：`9a322284ca6493ea11f56338ef75c303a0e61fc5`，另含 2026-12-07 时工作树的 6 个未提交改动（PLY 输入暂存与 `--cleanup`）。
- SUPER 与 RoboKit 都是 git submodule，分支均为 `foundry`（`https://github.com/ZhaoQiiiii/SUPER`、`https://github.com/ZhaoQiiiii/RoboKit`）。版本记录见 [`vendor/VENDORED.md`](vendor/VENDORED.md)。

## 公开入口

公开入口都在仓库根目录的 `pipelines/scene2data/scripts/`：

- [`run_collect.sh`](../../pipelines/scene2data/scripts/run_collect.sh)：采集与管理
- [`run_build.sh`](../../pipelines/scene2data/scripts/run_build.sh)：在采集容器内编译 SUPER 工作区（首次采集前必须执行一次）
- [`run_setup.sh`](../../pipelines/scene2data/scripts/run_setup.sh)：构建采集与预处理镜像

```bash
bash pipelines/scene2data/scripts/run_collect.sh --help
bash pipelines/scene2data/scripts/run_collect.sh --scene 0001_839920
bash pipelines/scene2data/scripts/run_setup.sh all
bash pipelines/scene2data/scripts/run_build.sh
bash pipelines/scene2data/scripts/run_build.sh --rebuild
```

`run_collect.sh` 支持的模式：`scene`（默认）、`all`、`batch`、`manager`；编译与镜像构建使用独立入口 `run_build.sh` 和 `run_setup.sh`。

## 运行标识

- 采集镜像：`zero-foundry:scene2data`
- 渲染镜像：`robokit:latest`
- 预处理镜像：`splat-transform:latest`
- 容器内仓库挂载：`/workspace/ZeroFoundry`
- 容器内 Python venv：`/opt/zero-foundry`
- 容器名与 tmux 会话名：`zero-foundry`
- JSON schema 前缀：`zero-foundry/`

## 目录

| 路径 | 用途 |
| --- | --- |
| `configs/` | 采集 YAML 配置（`base.yaml` 与覆盖示例） |
| `scripts/` | 宿主机与容器内脚本 |
| `tools/` | 批量调度、导航评估与点云加工工具 |
| `tests/` | `unittest` 测试 |
| `vendor/SUPER/` | SUPER 规划器源码（git submodule，分支 `foundry`） |
| `vendor/RoboKit/` | RoboKit 工具源码（git submodule，分支 `foundry`） |
| `data/` | 采集输出（git 忽略） |
| `temp/` | 临时文件（git 忽略） |

运行日志写到模块内的 `pipelines/scene2data/logs/<时间戳>/`（已 git 忽略）。

## 环境与测试

宿主机依赖放在模块自己的 `.venv`，不要使用仓库根 `.venv`：

```bash
bash pipelines/scene2data/scripts/host/setup_venv.sh
pipelines/scene2data/.venv/bin/python -m unittest discover -s pipelines/scene2data/tests -v
```

根目录的 pytest 通过 `pipelines/pyproject.toml` 的 `norecursedirs` 跳过本模块；采集测试必须用上面的独立命令运行。

## WAM 训练包导出

采集成功归档后，`collect_scene.sh` 会自动调用独立入口生成 Phase 1/Phase 2 训练包：

```bash
bash pipelines/scene2data/scripts/build_wam_dataset.sh \
  --config pipelines/scene2data/configs/base.yaml \
  --source pipelines/scene2data/data/staging/<dataset>/<scene>/point \
  --output pipelines/scene2data/data/wam
```

输出是 `<output>/<export_id>/dataset.json` 加 `clips/<clip_id>/`；同一份 `depth.npy` 被 `samples.npz` 和可选的 `phase2_samples.npz` 共用。原始采集目录不移动、不删除；导出失败可用同一命令重试，已发布的同身份结果会被复用。

配置在 YAML 的 `wam_export` 段：

```yaml
wam_export:
  enabled: true
  phases: [1, 2]
  v_cmd_mps: null   # null 时只允许 Phase 1
  output_dir: ""    # 空 = <data_output_dir>/wam
```

退出码约定：

- `0`：采集/导出完成，请求的阶段均可用；
- `20`：训练包已发布，但请求了 Phase 2 而没有有效动作（或缺少 `v_cmd_mps`）；
- `21`：没有可发布的训练包（例如没有已关闭的 recording）；
- 采集本身失败时保持采集原退出码，不被导出状态覆盖。

`phase2_samples.npz` 只在 `K>0` 时存在；Phase 2 还要求渲染 pose 与图像的时间/身份关联已核实（`render_pose_verified=true`），当前真机采集默认为 false，需先完成渲染 bridge 的关联检查。

batch 模式不在 attempt 内自动导出；`scheduler.py` 只在 `manifest.commit_group` 接受并冻结逻辑组后，对 `artifacts/<scene_key>/<group_id>/<attempt_id>` 调用同一 `build_dataset`。

## 与视频模块的边界

- 采集模块不 import `pipelines/video2data/`，视频模块也不 import 本模块。
- 两者不共享 `configs/`、Python 环境、镜像或数据目录。
- 视频清洗仍使用 `pipelines/video2data/`、`pipelines/video2data/scripts/pipeline/`、根 `configs/` 和根 `.venv`。

# scene2data — 场景数据采集模块

独立于视频清洗流程的场景数据采集模块。自带 `scripts/`、`tools/`、`configs/`、`vendor/` 和测试，运行环境不与 `runtime/video2data/` 共享。

## 来源

- 上游采集仓库提交：`9a322284ca6493ea11f56338ef75c303a0e61fc5`，另含 2026-12-07 时工作树的 6 个未提交改动（PLY 输入暂存与 `--cleanup`）。
- SUPER 以普通源码副本放在 `vendor/SUPER/`；RoboKit 是 git submodule（`https://github.com/ZhaoQiiiii/RoboKit`，分支 `foundry`）。版本记录见 [`vendor/VENDORED.md`](vendor/VENDORED.md)。

## 公开入口

公开入口都在仓库根目录的 `runtime/scene2data/scripts/`：

- [`run_collect.sh`](../../runtime/scene2data/scripts/run_collect.sh)：采集与管理
- [`run_build.sh`](../../runtime/scene2data/scripts/run_build.sh)：在采集容器内编译 SUPER 工作区（首次采集前必须执行一次）
- [`run_setup.sh`](../../runtime/scene2data/scripts/run_setup.sh)：构建采集与预处理镜像

```bash
bash runtime/scene2data/scripts/run_collect.sh --help
bash runtime/scene2data/scripts/run_collect.sh --scene 0001_839920
bash runtime/scene2data/scripts/run_setup.sh all
bash runtime/scene2data/scripts/run_build.sh
bash runtime/scene2data/scripts/run_build.sh --rebuild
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
| `vendor/SUPER/` | vendored SUPER 规划器源码 |
| `vendor/RoboKit/` | RoboKit 工具源码（git submodule，分支 `foundry`） |
| `data/` | 采集输出（git 忽略） |
| `temp/` | 临时文件（git 忽略） |

运行日志写到模块内的 `runtime/scene2data/logs/<时间戳>/`（已 git 忽略）。

## 环境与测试

宿主机依赖放在模块自己的 `.venv`，不要使用仓库根 `.venv`：

```bash
bash runtime/scene2data/scripts/host/setup_venv.sh
runtime/scene2data/.venv/bin/python -m unittest discover -s runtime/scene2data/tests -v
```

根目录的 pytest 通过 `runtime/pyproject.toml` 的 `norecursedirs` 跳过本模块；采集测试必须用上面的独立命令运行。

## 与视频模块的边界

- 采集模块不 import `runtime/video2data/`，视频模块也不 import 本模块。
- 两者不共享 `configs/`、Python 环境、镜像或数据目录。
- 视频清洗仍使用 `runtime/video2data/`、`runtime/video2data/scripts/pipeline/`、根 `configs/` 和根 `.venv`。

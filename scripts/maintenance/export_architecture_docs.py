"""Generate the reviewable architecture handbook from the same UI catalogue."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2] / "runtime"
sys.path.insert(0, str(ROOT))
from drone_pipeline.framework.architecture import check_architecture, code_tree, read_spec


def render():
    spec = read_spec()
    if not check_architecture(spec)["passed"]:
        raise ValueError("architecture_check_failed")
    text = """# 无人机数据管线：代码架构与扩展指南

沿用张航确认的职责目录与处理顺序，原始方案是架构基线。这里描述当前实现位置与扩展接口；具体模型和交接模块保留其来源与版本，不把规划能力写成已完成。

当前入口、异常筛查分支、页面与历史实验的位置见 [代码框架导读](CURRENT_CODE_FRAMEWORK.md)。本页是完整能力目录，规划项不代表已有实现。

![代码架构与数据流](assets/code-architecture.png)

交互页面：服务启动后打开 `/architecture`；本批真实耗时和切分结果在 `/overview`。视频各阶段独立运行见 [手动处理指南](MANUAL_STAGES.md)，对应页面 `/manual`。

## 1. 结构保持稳定，变化发生在接口处

```mermaid
flowchart TB
    G[Cap3D → Qwen Prompt → MiniMax] -->|generation Manifest| W[workflows：选择处理链路]
    V[已有视频 / SpatialVID] --> W
    W --> A[acquisition 接入]
    A --> P[processing 预处理 / 镜头检测与分析范围划分]
    P --> L[alignment 轨迹与源帧对应]
    L --> N[annotation 内容与指令比对]
    N --> S[segmentation 标注后切分]
    S --> C[conversion 冻结 review]
    C --> E[evaluation 独立回读验收]
    B[ROS bag] --> R[独立 ROS / BEV 分支]
    R --> C
    W -.共享机制.-> K[common：合同 / I-O / 存储 / 血缘 / 模型客户端]
    K --> O[OpenLineage → outbox → Marquez → PG]
    C --> F[文件 / Manifest]
    O --> U[review：复核 / 来源回查]
    F --> U
```

箭头表示视频主线依赖；质量检查贯穿过程，最终独立验收在发布后读取真实文件和血缘。预处理只划定模型要看的范围，不导出视频切片；对齐、标注完成后才生成 Segment。镜头候选不是动作事件，事件切分尚未实现。ROS 分支保留自己的依赖关系。

## 2. 完整代码树

规划路径不代表已有目录或可执行算子。`video_curation` 保留兼容导入；新算法在七类 `tasks` 中实现。

```text
""" + code_tree(spec) + "\n```\n\n## 3. 模块的输入、算法与输出\n\n"
    for module in spec["modules"]:
        text += "### " + module["label"] + "\n\n"
        text += "实现位置：`" + module["path"] + "`。\n\n"
        for key, label in [("inputs", "输入"), ("method", "具体处理"), ("outputs", "输出"),
                           ("extension", "扩展方式"), ("limits", "当前边界")]:
            text += "- **" + label + "**：" + module[key] + "\n"
        text += "\n"
    text += """## 4. 新增能力的固定做法

| 变化 | 修改位置 | 必须验证 |
|---|---|---|
| 新数据来源 | 来源适配、configs/sources、接入合同 | 原始 ID/哈希、模态、时间轴、失败隔离 |
| 新模型后端 | 对应 tasks 适配器、模型配置 | 明确帧映射、输出数量、版本、超时与缺失值 |
| 新切分策略 | segmentation，必要时复用预处理索引 | 边界覆盖、短尾、不跨硬边界、片段回查 |
| 新业务流程 | workflows + FAMILIES | 复用注册算子，显式依赖、状态、恢复与血缘 |
| 新平台环境 | deploy、启动配置、存储适配 | 文件可达、幂等重试、Run ID、持久化和费用责任 |

统一连接点：输入引用与参数 + TaskContext → TaskResult（产物引用、执行状态、质量、错误码）。数据对象为 Asset → Episode → Segment → Dataset Version。生成端通过不可变 generation Manifest 交接。

新增算法不用重搭血缘；每阶段通过公共适配记录输入输出、参数和版本。断线补事件，已校验产物继续复用。流程改动创建新 Run，不改写历史快照。

## 5. 架构如何避免再次偏离

`AGENTS.md` 约束职责和主顺序。`configs/architecture.json` 为图、代码树和模块说明提供同一份清单。检查会读取实际文件、算子注册表和 Workflow 中的 steps，拒绝目录缺失、入口退回兼容层、顺序改变或假实现。

```bash
PYTHONPATH=runtime python -m drone_pipeline.framework architecture
python scripts/maintenance/export_architecture_docs.py --check
PYTHONPATH=runtime python -m pytest runtime/tests/test_architecture.py -q
```

源码结构检查不替代模型、数据质量和生产验收。最新 200 条多来源样本的实际结果、算法和启动方式见 [CAPTION_BATCH.md](CAPTION_BATCH.md)，从入口读代码见 [READ_CODE.md](READ_CODE.md)。早期验证记录保留在 [VALIDATION.md](VALIDATION.md)、[OPERATOR_POC.md](OPERATOR_POC.md) 和 [SPATIALVID_BENCHMARK.md](SPATIALVID_BENCHMARK.md)，其中计划数不能当作完成数。中文展示规则见 [DISPLAY_EVIDENCE.md](DISPLAY_EVIDENCE.md)。

## 6. 平台对接边界

当前文件和 Manifest 在服务器 `/diff`；Marquez 使用 PG 保存血缘。本次未交付业务 PG 登记查询、LAS/EMR 运行、VKE 运维、ByteHouse/Catalog 或 TOS 视频发布。它们是外部平台接入项，不能在图上标成完成。

建议平台先调用现有 CLI 或镜像，联调一条真实样例：输入可读、结果可回读、业务登记、血缘上报与失败恢复。业务表字段、运行 ID、接口实现、部署维护和计费分别约定，不因开通数据库就默认业务接口已交付。

本页由 `scripts/maintenance/export_architecture_docs.py` 生成；修改架构清单后重新生成并检查。图由 `tests/architecture_browser.cjs` 从同一交互页面导出。
"""
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = ROOT / "handbook/ARCHITECTURE.md"
    text = render()
    if args.check:
        if not target.exists() or target.read_text() != text:
            raise SystemExit("architecture_document_out_of_date")
        print("architecture_document_matches_source")
    else:
        target.write_text(text, encoding="utf-8")
        print(target)

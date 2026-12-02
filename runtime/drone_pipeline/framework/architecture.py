"""Read-only architecture catalogue and checks against actual executable wiring.

This does not change task scheduling. Planned paths are documentation, never
placeholder implementations. Implementation availability is not run success.
"""
import ast
import json
from pathlib import Path

from common.core import CATEGORIES
from drone_pipeline.tasks.registry import REGISTRY, VIDEO_ORDER

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "drone_pipeline/configs/architecture.json"
# Intentional: the annotation stage invokes the shared evaluation entrypoint.
CROSS_CATEGORY = {"semantic_gate": "evaluation"}


def read_spec():
    return json.loads(SPEC.read_text(encoding="utf-8"))


def module_path(root, module):
    path = root.joinpath(*module.split("."))
    return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")


def check_architecture(spec=None, root=ROOT, operators=None):
    """No GPU imports, services, credentials, or data writes are needed."""
    spec = spec if spec is not None else read_spec()
    root = Path(root)
    operators = REGISTRY.describe() if operators is None else operators
    errors = []
    if spec.get("categories") != list(CATEGORIES):
        errors.append("responsibility_categories_changed")
    if spec.get("video_order") != list(VIDEO_ORDER):
        errors.append("documented_video_order_differs_from_registry")
    ids = [m["id"] for m in spec["modules"]]
    if len(ids) != len(set(ids)):
        errors.append("duplicate_module_id")
    for category in CATEGORIES:
        expected = "drone_pipeline/tasks/" + category
        if not any(m["id"] == category and m["path"] == expected for m in spec["modules"]):
            errors.append("missing_canonical_category:" + category)
    checked_paths = set()
    for module in spec["modules"]:
        for node in [module, *module["children"]]:
            path = Path(node["path"])
            if path.is_absolute() or ".." in path.parts:
                errors.append("unsafe_architecture_path:" + str(path))
            elif node["state"] not in {"implemented", "partial", "planned"}:
                errors.append("unknown_capability_state:" + str(path))
            elif node["state"] != "planned":
                checked_paths.add(str(path))
                source_root = root.parent if path.parts[0] in {"scripts", "web"} else root
                if not (source_root / path).exists():
                    errors.append("missing_implementation_path:" + str(path))
    for op in operators:
        if op["availability"] != "implemented":
            continue
        module, _, function = op["target"].partition(":")
        category = CROSS_CATEGORY.get(op["name"], op["category"])
        if not module.startswith("drone_pipeline.tasks." + category + "."):
            errors.append("operator_outside_responsibility:" + op["name"])
        path = module_path(root, module)
        if not path.is_file():
            errors.append("operator_module_missing:" + op["name"])
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        names.update(a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom) for a in n.names)
        if function not in names:
            errors.append("operator_function_missing:" + op["name"])
    # Compare the real Workflow steps, not just two copies of documentation.
    path = root / "drone_pipeline/workflows/web_video_to_dataset/workflow.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    steps = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "steps" for t in n.targets)]
    actual = []
    if len(steps) == 1 and isinstance(steps[0], ast.List):
        actual = [n.elts[0].value for n in steps[0].elts if isinstance(n, ast.Tuple)
                  and isinstance(n.elts[0], ast.Constant)]
    if actual != list(VIDEO_ORDER[:-1]):
        errors.append("executable_workflow_order_changed")
    return {"passed": not errors, "errors": errors, "checked_paths": len(checked_paths),
            "registered_operators": len(operators), "scope": "源码目录、算子归属及执行顺序；不是模型或生产环境验收"}


def architecture():
    spec = read_spec()
    return dict(spec, operators=REGISTRY.describe(), verification=check_architecture(spec))


def code_tree(spec=None):
    spec = spec if spec is not None else read_spec()
    states = {"implemented": "已实现", "partial": "部分实现", "planned": "规划"}
    nodes = {}
    for module in spec["modules"]:
        for node in [module, *module["children"]]:
            parts = Path(node["path"]).parts
            for i in range(1, len(parts) + 1):
                nodes.setdefault(parts[:i], None)
            nodes[parts] = node
    # Keep compatibility explicitly visible, without presenting it as duplicate work.
    for path, label in [("drone_pipeline/video_curation", "旧入口兼容；算法已迁出"),
                        ("wm_pipeline", "旧业务线，未整体重构"), ("wam_pipeline", "旧业务线，未整体重构"),
                        ("tests", "回归、合同、恢复与架构检查")]:
        nodes[tuple(Path(path).parts)] = {"label": label, "state": "partial"}
    priority = {name: i for i, name in enumerate(["common", "drone_pipeline", "configs", "schemas", "framework",
                "nav_generation", "workflows", "tasks", *CATEGORIES, "multisource", "video_curation", "review", "deploy",
                "wm_pipeline", "wam_pipeline", "tests"])}
    lines = ["drone-data-pipeline/  # 当前仓库根目录；职责沿用原 data_pipeline 设计"]
    def visit(parent, prefix):
        children = sorted([p for p in nodes if p[:-1] == parent], key=lambda p: (priority.get(p[-1], 99), p[-1]))
        for index, path in enumerate(children):
            last = index == len(children) - 1
            node = nodes[path]
            suffix = "" if Path(path[-1]).suffix else "/"
            caption = "" if node is None else "  【" + states[node["state"]] + "】" + node["label"]
            lines.append(prefix + ("└── " if last else "├── ") + path[-1] + suffix + caption)
            visit(path, prefix + ("    " if last else "│   "))
    visit((), "")
    return "\n".join(lines)

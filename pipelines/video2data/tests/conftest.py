"""Pytest path setup for pipeline tests."""

import sys
from pathlib import Path

# scripts/ 在仓库根目录；从 pipelines/ 运行测试时需要根目录可导入。
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

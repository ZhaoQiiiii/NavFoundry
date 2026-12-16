# Web

主链结果的只读展示与人工复核入口。后端只读取已发布产物，不从页面启动计算或模型。

## 后端

| 模块 | 用途 |
| --- | --- |
| `backend/server.py` | 单批次复核页面与 `/api/*` 路由 |
| `backend/dataset_review.py` | 已发布 sequence dataset 的只读复核 |
| `backend/manual_preview.py` | 手动阶段计划预览 |
| `backend/presentation.py` | 展示字段整理 |
| `backend/recipes.py` | 当前配置对应的算子说明 |
| `backend/resources.py` | 页面与静态资源定位 |
| `review_server.py` | 只读发布物复核服务（systemd 入口） |

## 页面

`frontend/pages/` 保留主链页面：`index`、`overview`、`dataset_index`、`dataset_review`、`manual`、`results`、`lineage`、`intermediates`、`timing`、`feedback_review`。`frontend/assets/` 放对应 JS/CSS。

## 入口

```bash
# 单批次
bash scripts/review/serve_results.sh --root <work-root> --run-id <UUID> --port 18113

# 已发布 dataset
PYTHONPATH=pipelines:. .venv/bin/python scripts/review/serve_dataset.py --dataset-dir <published-dataset> --port 18140

# 发布物复核服务（systemd 使用同一模块）
PYTHONPATH=pipelines:. python -m video2data.web.review_server --root <root> --port 8097
```

页面只读；人工复核写入独立的 review 记录，不覆盖已冻结产物。

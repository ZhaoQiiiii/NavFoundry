# Web 前端与后端

`frontend/` 管理页面与静态资源；`backend/` 提供 HTTP 服务、展示 API、预览及报告导出。数据处理使用的发布包读取、来源回查和复核记录逻辑保留在 `pipelines/video2data/publication.py`，后端调用这些业务接口。

本目录是 `video2data` 的展示层：Python 导入路径为 `video2data.web.backend.*`，与视频清洗主线同包交付，但主流程不会 import 它。

```text
web/
├── frontend/
│   ├── pages/     HTML 页面与导出模板
│   └── assets/    JS、CSS；导出报告会复制到输出目录
└── backend/
    ├── resources.py   统一资源定位：page_path() / asset_path()
    ├── server.py      页面、API 与媒体服务
    ├── collection.py  多批次只读入口
    ├── dataset_review.py  managed 包复核服务（页面/数组/证据/意见）
    └── ...            展示、导出和复核接口模块
```

## 资源定位

Python 代码统一通过 `video2data.web.backend.resources` 读取页面和资源：

```python
from video2data.web.backend.resources import asset_path, page_path

page_path("manual.html")            # 绝对路径，位于 video2data/web/frontend/pages/
asset_path("feedback_review.js")    # 绝对路径，位于 video2data/web/frontend/assets/
```

- 路径由模块位置推导，与进程工作目录无关。
- 只接受所属目录内的文件名；绝对路径、目录穿越和子目录名都会抛出 `ValueError`。
- 文件缺失抛出 `FileNotFoundError`，错误信息包含完整路径。
- 导出报告继续把所需 HTML、JS、CSS 复制到输出目录，并使用相对裸文件名引用；报告不依赖仓库路径。

## 页面路由

`video2data.web.backend.server` / `.collection` 继续使用原有 URL：

| 路由 | 页面 |
|---|---|
| `/`、`/overview`、`/timing`、`/lineage`、`/intermediates` | `index.html`、`overview.html`、`timing.html`、`lineage.html`、`intermediates.html` |
| `/manual`、`/results` | `manual.html`、`results.html` |
| `/comparison`、`/specialists`、`/screening` | `annotation_comparison.html`、`specialists.html`、`physical_screening.html` |

配套 JS/CSS 由服务端按裸文件名提供：仅当文件位于 `video2data/web/frontend/assets/` 时返回，MIME 由扩展名决定（`.js` → `text/javascript`，`.css` → `text/css`）。仓库其他目录不会作为静态目录开放。

其余页面由发布/导出模块复制到展示目录后，由 `video2data.web.backend.static_server` 或既有静态站点提供，例如 `dense_review.html`、`feedback_review.html`、`prompt_human.html`、`prompt_screening_*.html`、`r2v_quality.html`、`background_studio.html`。需要配套资源的页面（`feedback_review.*`、`prompt_human*`）在导出时会把 JS/CSS 复制到同一目录。

## 启动

```bash
# 单批次结果页
PIPELINE_PYTHON="$PWD/.venv/bin/python" bash pipelines/video2data/scripts/review/serve_results.sh --config /absolute/batch.json --run-id RUN_ID --port 18139

# 多数据集只读页
PIPELINE_PYTHON="$PWD/.venv/bin/python" bash pipelines/video2data/scripts/review/serve_collection.sh --plan /absolute/plan.json --port 18139

# managed 数据集包（training/reports/review）
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/review/serve_dataset.py \
  --dataset-dir /absolute/output/dataset_<id> --port 18140
```

`pipelines/video2data/scripts/common.sh` 会设置 `pipelines/` 与仓库根目录的 `PYTHONPATH`；页面和资源通过 `resources.py` 定位，因此从其他工作目录启动服务也能读取。

## Managed 数据集复核

`dataset_review.html` 与 `dataset_review.{js,css}` 随 managed 包复制到 `review/index.html`、`review/assets/`。服务只绑定 `127.0.0.1`，所有读取都通过包内清单和 `safe_child` 定位：

| 路由 | 用途 |
| --- | --- |
| `/review/index.html`、`/review/assets/*` | 包内静态页面与资源 |
| `/api/dataset`、`/api/sample` | 清单、训练索引、九帧索引与 State–Goal |
| `/api/reports?stage=...` | 阶段报告 |
| `/api/frame?...&kind=depth|color` | 按需生成深度/RGB PNG，不写回包 |
| `/api/trajectory` | 轨迹 JSON |
| `/media?path=...` | 清单内证据/预览，支持 Range |
| GET/POST `/api/decisions` | 读取/追加人工意见（同源提交，追加式） |

页面不使用外部 CDN；`review/decisions.jsonl` 与运行期锁不属于冻结清单，追加意见不会改变包完整性。

## 静态部署

- `frontend/pages/` 与 `frontend/assets/` 不是可直接打开的网站根目录；页面中的 JS/CSS 使用相对裸文件名。
- 若把 `local_evidence.html`、`terra_human.html` 等页面复制到普通静态目录，需要把对应资源（如 `prompt_human_models.js`）复制到页面同目录，或由服务端按上述路由提供。
- 页面随 `pipelines/video2data/web/` 一起交付；复制 `pipelines/` 即可带齐，不再需要单独复制仓库根的 `web/`。
- `pipelines/pyproject.toml` 的 package-data 已声明 `video2data.web` 的页面和资源，构建 wheel/sdist 时会一并携带。
- Python 导入使用 `video2data.web.backend.*`；从其他工作目录运行时需要 `pipelines/` 在 `PYTHONPATH` 中。

## 维护约定

- 新增服务端页面放入 `frontend/pages/`，并在 `backend/server.py` 或 `collection.py` 增加路由。
- 新增导出页面或模板放入 `frontend/pages/`，通过 `page_path()` 读取。
- 新增 JS/CSS 放入 `frontend/assets/`，通过 `asset_path()` 复制或提供；导出报告保持相对裸文件名。
- 历史 handbook 或冻结实验记录中出现的 `review/*.html` 字样属于历史说明，不随本次迁移批量改写。

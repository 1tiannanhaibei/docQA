# CLEANUP_LOG — 项目目录整理记录

整理时间: 2026-05-23

## 新建目录

| 目录 | 用途 |
|------|------|
| `src/` | 核心源码（问答 agent、检索器、预处理、术语桥接） |
| `scripts/` | 评测与基准测试脚本 |
| `web/` | Web 界面 |
| `docs/` | 项目文档 |
| `outputs/` | 评测报告输出 |

## 文件移动记录

### 根目录脚本 → src/

| 原路径 | 新路径 |
|--------|--------|
| `docqa/pdf_parser.py` | `src/pdf_parser.py` |
| `preprocess.py` | `src/preprocess.py` |
| `term_bridge.py` | `src/term_bridge.py` |

### 根目录脚本 → scripts/

| 原路径 | 新路径 |
|--------|--------|
| `gte_baseline.py` | `scripts/baseline.py` |
| `showdown_gte_only.py` | `scripts/showdown.py` |
| `evaluate.py` | `scripts/evaluate.py` |
| `embedding_showdown.py` | `scripts/embedding_showdown.py` |

### 根目录脚本 → web/

| 原路径 | 新路径 |
|--------|--------|
| `app_web.py` | `web/gradio_app.py` |

### 文档搬迁

| 原路径 | 新路径 |
|--------|--------|
| `doc/API_TUTORIAL.md` | `docs/API_TUTORIAL.md` |
| `doc/ARCHITECTURE.md` | `docs/ARCHITECTURE.md` |

### 报告搬迁

| 原路径 | 新路径 |
|--------|--------|
| `data/showdown_result.md` | `outputs/showdown_result.md` |
| `data/embedding_showdown_report.csv` | `outputs/embedding_showdown_report.csv` |

## 新增文件

| 文件 | 说明 |
|------|------|
| `src/__init__.py` | 包标记 |
| `src/retriever.py` | 章节检索器，负责书籍加载、KG 路由、上下文组装（拆自 app_v3.py Step 1-2） |
| `src/agent.py` | 问答 Agent，负责答案生成与二次验证（拆自 app_v3.py Step 3-4） |
| `src/app.py` | 主入口 CLI，调用 retriever + agent（替代 app_v3.py 的 main 函数） |

## 导入修改记录

| 文件 | 修改 |
|------|------|
| `src/term_bridge.py` | `PROJECT_ROOT` → `parent.parent`（适配 src/ 下一级） |
| `src/preprocess.py` | 新增 `sys.path.insert` 指向项目根目录 |
| `scripts/baseline.py` | `PROJECT_ROOT` → `parent.parent` |
| `scripts/showdown.py` | `PROJECT_ROOT` → `parent.parent`；`OUTPUT_MD` → `outputs/` |
| `scripts/embedding_showdown.py` | `PROJECT_ROOT` → `parent.parent`；`OUTPUT_CSV` → `outputs/` |
| `scripts/evaluate.py` | 新增 `sys.path.insert`；`OUTPUT_*` → `outputs/` |
| `web/gradio_app.py` | 新增 `sys.path.insert`；`from preprocess` → `from src.preprocess` |
| `docqa/pipeline.py` | `from .pdf_parser` → `from src.pdf_parser` |
| `app_v3.py` | `from preprocess` → `from src.preprocess` |

## 保留在根目录的文件

- `README.md`, `CHANGELOG.md`, `EMBEDDING_TALKING_POINTS.md`
- `app_v1.py`, `app_v2.py`, `app_v3.py` (历史版本/演示)
- `pyproject.toml`, `.env`
- `docqa/` 包（config, conversation, pipeline, text_splitter, vector_store, pdf_chapter_parser, cli）
- `data/`, `.models/`, `tests/`, `examples/`

## 验证结果

- `python src/app.py` — 正常启动（无数据时优雅退出）
- `python scripts/baseline.py` — 正常运行，输出 80% Top-1, 100% Top-3
- `python scripts/showdown.py` — 正常运行
- `from src.retriever/agent/term_bridge/preprocess/pdf_parser` — 全部导入成功
- `from docqa.pipeline import DocQA` — 导入正常

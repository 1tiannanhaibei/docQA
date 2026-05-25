# CHANGELOG

## v3.0.0 (2026-05-11) — 知识图谱增强

### 新增

#### 知识图谱预处理 (`preprocess.py`)
- `KnowledgeGraphBuilder` 类：拼接全书所有章节 → 调用 DeepSeek-V4 → 抽取概念和关系
- 输出 `knowledge_graph.json`：包含核心概念（名称、定义、章节）和三元组关系
- CLI: `python preprocess.py` (全部) / `python preprocess.py --book 书名` (指定)

#### app_v3.py — 图谱增强问答
- **四步推理流程**:
  1. 图谱路由：问题 + KG → 相关概念 + 章节
  2. 上下文组装：加载匹配章节全文
  3. 带来源回答：强制标注 `[来源：第X章 第Y段]`
  4. 二次验证：审核答案是否严格基于原文，删除/修正超出范围内容
- 启动时自动检测并构建缺失的知识图谱
- 交互菜单：`1.提问 | 2.切换书籍 | 3.KG摘要 | 4.重建KG | 5.退出`
- 打印每步耗时日志

#### 基准评测 (`evaluate.py`)
- 20 道测试题 (`data/questions.json`)
- 双模式对比：全文检索 vs 图谱增强
- 指标：字数、引用标注率、引用数量、耗时
- 输出 CSV 报表 (`data/eval_results.csv`)

#### 文档
- `doc/ARCHITECTURE.md`：系统架构说明（数据流图、模块层次、扩展指南）

---

## v2.0.0 (2026-05-11) — 章节级 RAG

### 新增

#### PDF 章节解析 (`docqa/pdf_chapter_parser.py`)
- 自动扫描 `data/` 下所有 `.pdf` 文件
- 按章节（"第X章" / "Chapter X" / "第X节"）智能拆分
- 每章保存为独立 `.txt` 文件到 `data/parsed/<书名>/chapter_XX.txt`
- 自动生成 `book_index.json`，包含章节标题、起始页码和 AI 摘要

#### app_v1.py — 基础问答
- 加载 `data/parsed/` 下所有解析后的 `.txt` 文件
- 拼接全文作为上下文，调用 DeepSeek API 回答

#### app_v2.py — 多书籍智能问答
- 多轮对话（保留最近 5 轮）、书籍切换、章节索引、智能匹配
- 交互菜单驱动

#### 单元测试 (`tests/`)
- `test_pdf_parser.py`：章节检测、提取、摘要、索引、文件保存
- `test_app_v2.py`：书籍管理、对话历史、章节匹配、上下文构建

#### 文档
- `doc/API_TUTORIAL.md`：中文模块调用教程

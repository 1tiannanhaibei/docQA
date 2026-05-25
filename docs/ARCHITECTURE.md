# DocQA 系统架构说明

## 1. 系统概览

DocQA 是一个基于 DeepSeek-V4 的长文档问答系统，支持从 PDF 解析到知识图谱增强问答的完整流程。

## 2. 数据流

```
                             ┌─────────────────────┐
                             │   data/*.pdf        │
                             │   (原始教材 PDF)     │
                             └────────┬────────────┘
                                      │
                         ┌────────────▼────────────┐
                         │  pdf_chapter_parser.py  │
                         │  - pdfplumber 提取文本   │
                         │  - 章节检测 + 拆分       │
                         │  - DeepSeek 生成摘要     │
                         └────────┬────────────────┘
                                  │
                         ┌────────▼────────────────┐
                         │   data/parsed/<book>/   │
                         │   ├── chapter_01.txt    │
                         │   ├── chapter_02.txt    │
                         │   ├── book_index.json   │
                         │   └── ...               │
                         └────────┬────────────────┘
                                  │
              ┌───────────────────┼───────────────────┐
              │                   │                   │
     ┌────────▼────────┐  ┌──────▼───────┐  ┌────────▼────────┐
     │  app_v1.py      │  │  app_v2.py   │  │  app_v3.py      │
     │  全文拼接问答    │  │  章节级 RAG  │  │  KG 增强问答    │
     │  (单轮, 无历史) │  │  (摘要路由)  │  │  (图谱路由+验证) │
     └─────────────────┘  └──────────────┘  └─────────────────┘
                                    │                   │
                                    │           ┌───────▼────────┐
                                    │           │ preprocess.py  │
                                    │           │ 拼接全书 → KG  │
                                    │           │ knowledge_     │
                                    │           │ graph.json     │
                                    │           └────────────────┘
                                    │
                         ┌──────────▼───────────┐
                         │  DeepSeek-V4 API     │
                         │  (deepseek-chat)     │
                         │  - 阅读理解          │
                         │  - 摘要生成          │
                         │  - KG 抽取           │
                         │  - 路由判断          │
                         │  - 答案验证          │
                         └──────────────────────┘
```

## 3. 模块层次

```
┌──────────────────────────────────────────────┐
│              交互层 (CLI / Menu)              │
│   cli.py  |  app_v1.py  |  app_v2.py  |  app_v3.py  │
├──────────────────────────────────────────────┤
│               推理层 (Reasoning)              │
│   conversation.py  |  app_v3 四步流程         │
│   (路由 → 上下文 → 回答 → 验证)              │
├──────────────────────────────────────────────┤
│               检索层 (Retrieval)              │
│   vector_store.py (ChromaDB + GTE)           │
│   app_v2 摘要路由  |  app_v3 KG 路由          │
├──────────────────────────────────────────────┤
│               存储层 (Storage)                │
│   data/parsed/<book>/                         │
│   ├── chapter_*.txt        章节全文           │
│   ├── book_index.json      章节索引           │
│   └── knowledge_graph.json 知识图谱           │
├──────────────────────────────────────────────┤
│            预处理层 (Preprocessing)           │
│   pdf_chapter_parser.py (PDF → 章节)          │
│   preprocess.py (章节 → KG)                   │
└──────────────────────────────────────────────┘
```

## 4. 各模块职责与接口

### 4.1 预处理层

| 模块 | 输入 | 输出 | 核心类 |
|------|------|------|--------|
| `pdf_chapter_parser.py` | PDF 文件 | chapter_*.txt, book_index.json | `PDFChapterParser` |
| `preprocess.py` | chapter_*.txt | knowledge_graph.json | `KnowledgeGraphBuilder` |

### 4.2 存储层

章节全文以 `.txt` 存储，索引和 KG 为 JSON：

```json
// book_index.json
{
  "book_name": "...",
  "total_chapters": N,
  "chapters": [
    {"file": "chapter_01.txt", "title": "第一章 ...", "page": 1, "summary": "..."}
  ]
}

// knowledge_graph.json
{
  "book_name": "...",
  "concept_count": N,
  "relation_count": M,
  "concepts": [
    {"name": "...", "definition": "...", "chapters": ["第一章", "第二章"]}
  ],
  "relations": [
    ["概念A", "关系描述", "概念B"]
  ]
}
```

### 4.3 检索层

Embedding 模型: GTE (general-text-embedding) chinese-base，768 维，196 MB。

与 BAAI/bge-large-zh-v1.5 (1024 维, 1242 MB) 横向对比，在 20 题章节检索任务上：

| 模型 | Top-1 | Top-3 | 耗时 | 体积 |
|------|-------|-------|------|------|
| GTE chinese-base | 80% | 100% | 130.7 ms | 196 MB |
| GTE + term_bridge | 85% | 100% | 518.8 ms | 196 MB |
| BGE-large-zh-v1.5 | 70% | 100% | 103.5 ms | 1242 MB |

GTE Top-1 领先 BGE 10 个百分点，体积仅 1/6。选型理由充分。

term_bridge 术语桥接层作为 Embedding 前置增强：TF-IDF 提取每章 Top-20 术语，检测查询中的术语并注入原文定义句，修复短文本 embedding 的近义词混淆（如 Q9 "问题" vs "核心议题"，从 Top-3 修复为 Top-1）。零训练、零侵入下游链路。

| 模块 | 策略 | 适用场景 |
|------|------|----------|
| `vector_store.py` | GTE + 术语桥接语义检索 | 跨文档模糊搜索 |
| `app_v2.py` | 章节摘要匹配 (LLM 路由) | 章节级精准定位 |
| `app_v3.py` | KG 概念匹配 (LLM 路由) | 跨章节概念推理 |

### 4.4 推理层

app_v3 的四步流程：

```
Step 1: 图谱路由
  输入: 用户问题 + knowledge_graph.json
  输出: {"concepts": [...], "chapters": [...]}
  耗时: ~1-2s

Step 2: 上下文组装
  输入: 匹配章节列表
  输出: 章节全文拼接 (字符串)
  耗时: <0.1s

Step 3: 带来源的回答
  输入: 上下文 + 问题 + 来源标注指令
  输出: 带 [来源：第X章 第Y段] 的初步答案
  耗时: ~2-5s

Step 4: 二次验证
  输入: 初步答案 + 原文 + 验证指令
  输出: 修正后的最终答案
  耗时: ~2-5s
```

## 5. 扩展指南

### 5.1 添加新的文档格式

在 `pdf_chapter_parser.py` 同级新建解析器，实现相同的 `extract_chapters` 接口：

```python
class DocxChapterParser:
    def extract_chapters(self, filepath: Path) -> list[dict]:
        # 返回 [{"title": "...", "page": 1, "text": "..."}]
        pass
```

### 5.2 替换 KG 存储后端

当前 KG 为 JSON 文件。若需切换到图数据库（如 Neo4j），修改 `KnowledgeGraphBuilder._save_graph` 和 `KGEnhancedQA._load_all_books` 两个方法即可。

### 5.3 添加新的评估指标

在 `evaluate.py` 中添加新的指标函数，并在 `run_eval` 中调用。现有指标：
- `word_count()` — 中文字数
- `has_citation()` — 是否包含来源标注
- `count_citations()` — 来源标注数量

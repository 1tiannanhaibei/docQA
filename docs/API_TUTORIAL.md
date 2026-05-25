# API 调用教程

本文档面向新队友，解释 DocQA 项目各模块的职责和调用方式。

## 项目结构

```
docqa/
├── docqa/                      # Python 包
│   ├── config.py               # 全局配置
│   ├── pdf_parser.py           # PDF 全文解析（PyMuPDF）
│   ├── pdf_chapter_parser.py   # PDF 章节解析（pdfplumber + 章节检测）
│   ├── text_splitter.py        # 文本分割器
│   ├── vector_store.py         # ChromaDB 向量存储
│   ├── conversation.py         # 多轮对话管理
│   ├── pipeline.py             # DocQA 主流水线
│   └── cli.py                  # 交互式命令行
├── app_v1.py                   # 基础问答脚本
├── app_v2.py                   # 多书籍智能问答
├── tests/                      # 单元测试
└── data/                       # 数据目录
    ├── *.pdf                   # 原始 PDF 教材
    └── parsed/                 # 解析后的 txt + 索引
```

---

## 1. 配置管理 (`docqa/config.py`)

```python
from docqa.config import Config, get_config, set_config

# 方式 A：使用默认配置（自动读取 .env）
cfg = get_config()
print(cfg.api_key)       # DeepSeek API Key
print(cfg.chunk_size)    # 500

# 方式 B：自定义配置
my_config = Config(
    api_key="sk-xxx",
    chunk_size=800,
    temperature=0.5,
)
set_config(my_config)
```

配置项说明：

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `api_key` | 从 `.env` 读取 | DeepSeek API Key |
| `base_url` | `https://api.deepseek.com` | API 地址 |
| `llm_model` | `deepseek-chat` | 对话模型 |
| `embedding_model` | 本地 GTE chinese-base (768维, 196MB) | Embedding 模型，Top-1 80% (20题基准) |
| `chunk_size` | 500 | 文本块最大字符数 |
| `chunk_overlap` | 50 | 相邻块重叠字符数 |
| `top_k` | 5 | 检索返回片段数 |
| `temperature` | 0.7 | LLM 创造性参数 |
| `max_tokens` | 2048 | 最大输出长度 |

---

## 2. PDF 全文解析 (`docqa/pdf_parser.py`)

用于按页提取 PDF 文本（不分章节）。

```python
from docqa.pdf_parser import PDFParser

# 上下文管理器
with PDFParser("document.pdf") as parser:
    # 提取全文
    full_text = parser.parse()

    # 按页提取（带页码）
    pages = parser.parse_with_pages()
    for p in pages:
        print(f"第{p['page']}页: {p['text'][:50]}...")
```

---

## 3. PDF 章节解析 (`docqa/pdf_chapter_parser.py`)

将教材 PDF 按章节拆分为独立 txt 文件，并生成索引。

```python
from docqa.pdf_chapter_parser import PDFChapterParser

parser = PDFChapterParser(
    pdf_dir="data",              # PDF 来源目录
    output_dir="data/parsed",    # 输出目录
    # api_key 默认从 .env 读取
)

# 扫描所有 PDF
pdfs = parser.scan_pdfs()
print(f"找到 {len(pdfs)} 个 PDF")

# 处理全部
results = parser.process_all()

# 或处理单个
result = parser.process_one("data/textbook.pdf")
print(result["book_name"])
for ch in result["chapters"]:
    print(f"  {ch['title']} (第{ch['page']}页) — {ch['summary']}")
```

输出结构：
```
data/parsed/算法导论/
├── chapter_01.txt          # "第一章 算法基础"全文
├── chapter_02.txt          # "第二章 排序算法"全文
└── book_index.json         # 章节索引
```

`book_index.json` 格式：
```json
{
  "book_name": "算法导论",
  "total_chapters": 5,
  "chapters": [
    {
      "file": "chapter_01.txt",
      "title": "第一章 算法基础",
      "page": 1,
      "summary": "介绍算法复杂度分析与基本数据结构"
    }
  ]
}
```

命令行用法：
```bash
python -m docqa.pdf_chapter_parser              # 处理 data/ 下所有 PDF
python -m docqa.pdf_chapter_parser foo.pdf      # 处理指定 PDF
```

---

## 4. 向量存储 (`docqa/vector_store.py`)

基于 GTE chinese-base (768维, 196MB) 将文本块向量化存入 ChromaDB，支持语义检索。
在 20 题章节检索基准上 Top-1 80%、Top-3 100%，优于 BGE-large-zh-v1.5 的 70%。

配合 `term_bridge.py` 术语桥接增强后，Top-1 提升至 85%，修复了短文本 embedding 的近义词混淆问题。

```python
from docqa.vector_store import VectorStore

store = VectorStore()

# 添加文本块
chunks = [
    {"text": "Python 是一种解释型语言", "page": 1},
    {"text": "Java 需要编译后运行", "page": 2},
]
count = store.add_chunks(chunks)

# 语义搜索
results = store.search("什么是解释型语言？", top_k=3)
for r in results:
    print(f"第{r['page']}页 (相关度: {r['score']}): {r['text'][:50]}")

# 清空
store.clear()
```

---

## 5. 对话管理 (`docqa/conversation.py`)

管理多轮对话，自动注入检索上下文。

```python
from docqa.conversation import Conversation

conv = Conversation()

# 带上下文的问答
context = [{"text": "某章内容", "page": 5}]
answer = conv.ask("这个章节讲了什么？", context_chunks=context)

# 追问（自动携带历史）
answer = conv.ask("具体有哪些例子？", context_chunks=context)

# 查看历史
for msg in conv.history:
    print(f"{msg['role']}: {msg['content'][:50]}")

# 清空
conv.reset()
```

---

## 6. DocQA 流水线 (`docqa/pipeline.py`)

一键加载 PDF 并问答的封装。

```python
from docqa import DocQA

docqa = DocQA()

# 加载并索引 PDF
count = docqa.load_pdf("document.pdf")
print(f"索引了 {count} 个文本块")

# 问答
answer = docqa.ask("这个文档的核心观点是什么？")

# 仅检索
results = docqa.search("关键词")

# 重置
docqa.reset()
```

---

## 7. app_v1 / app_v2

```python
# app_v1: 简单加载 parsed txt → 拼接 → 问答
# 运行: python app_v1.py

# app_v2: BookQA 类 — 多书籍 + 多轮对话
from app_v2 import BookQA

qa = BookQA(parsed_dir="data/parsed")

# 列出可用书籍
books = qa.list_books()

# 切换书籍
qa.switch_book("算法导论")

# 查看章节索引
qa.show_index()

# 提问（自动匹配章节 + 携带历史）
answer = qa.ask("什么是动态规划？")
print(answer)

# 多轮追问
answer = qa.ask("上一个回答中的时间复杂度是多少？")
print(answer)
```

---

## 典型工作流

```bash
# Step 1: 把教材 PDF 放入 data/
cp ~/Downloads/algorithms.pdf data/
cp ~/Downloads/python_basics.pdf data/

# Step 2: 解析 PDF
python -m docqa.pdf_chapter_parser

# Step 3: 启动问答
python app_v2.py

# 在菜单中:
#   2 → 选择书籍
#   3 → 查看章节索引
#   1 → 提问
#   5 → 退出
```

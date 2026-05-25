# DocQA - 基于 DeepSeek-V4 的长文档问答工具

对 PDF 教材进行智能问答，支持从基础全文检索到知识图谱增强推理。

## 核心特性

- **知识图谱增强检索** — 预先构建跨章节概念关系网，支持"第三章的 A 理论与第七章的 B 模型有何矛盾"类综合题型，比纯向量检索更精准
- **术语桥接（term_bridge）** — 自动抽取教材专业术语，将学生口语化提问映射到教材书面语，检索命中率从 **80% → 85%**（L3 跨章推理难度 +20%）
- **可追溯引用** — 每条回答强制标注 `[来源：第X章 第Y段]`，支持二次验证审稿，杜绝幻觉
- **本地 Embedding + 离线可用** — GTE 中文模型仅 196MB，零网络延迟、零 API 成本，适配校园网内部署

## 版本演进

| 版本 | 文件 | 能力 |
|------|------|------|
| v1 | `app_v1.py` / `docqa/cli.py` | 全文拼接 + 向量检索问答 |
| v2 | `app_v2.py` | 章节级 RAG：章节拆分 → 摘要路由 → 3章精准定位 |
| v3 | `app_v3.py` | **知识图谱增强**：KG 路由 → 跨章推理 → 带来源标注 → 二次验证 |

## 快速开始

```bash
# 1. 安装
pip install -e .

# 2. 配置 API Key（编辑 .env 文件或设环境变量）
#    DEEPSEEK_API_KEY="sk-xxx"

# 3. 解析 PDF 教材
#    将 .pdf 放入 data/ 目录
python -m docqa.pdf_chapter_parser

# 4. 启动问答（推荐 v3）
python app_v3.py
```

## app_v3 工作流程

```
用户提问
  │
  ├→ Step 1: 图谱路由 —— DeepSeek 判断问题关联的概念和章节
  ├→ Step 2: 上下文组装 —— 加载匹配章节全文
  ├→ Step 3: 带来源回答 —— 强制标注 [来源：第X章 第Y段]
  └→ Step 4: 二次验证 —— 审核答案是否严格基于原文
```

## 项目结构

```
docqa/
├── docqa/                          # Python 包
│   ├── config.py                   # 全局配置
│   ├── pdf_parser.py               # PDF 全文解析 (PyMuPDF)
│   ├── pdf_chapter_parser.py       # PDF 章节解析 (pdfplumber)
│   ├── text_splitter.py            # 文本分割器
│   ├── vector_store.py             # ChromaDB 向量存储
│   ├── conversation.py             # 多轮对话管理
│   ├── pipeline.py                 # DocQA 主流水线
│   └── cli.py                      # 交互式命令行
├── preprocess.py                   # KG 构建预处理
├── app_v1.py                       # v1 基础全文问答
├── app_v2.py                       # v2 章节级 RAG
├── app_v3.py                       # v3 KG 增强问答
├── evaluate.py                     # 双模式基准评测
├── data/
│   ├── *.pdf                       # 原始 PDF 教材
│   ├── questions.json              # 评测题库
│   └── parsed/<book>/              # 解析结果
│       ├── chapter_01.txt          # 章节全文
│       ├── book_index.json         # 章节索引
│       └── knowledge_graph.json    # 知识图谱
├── tests/                          # 单元测试
├── doc/
│   ├── API_TUTORIAL.md             # 模块调用教程
│   └── ARCHITECTURE.md             # 系统架构说明
└── examples/
    └── basic_usage.py
```

## 配置项

| 配置 | 默认值 | 说明 |
|------|--------|------|
| `api_key` | 从 `.env` 读取 | DeepSeek API Key |
| `base_url` | `https://api.deepseek.com` | API 地址 |
| `llm_model` | `deepseek-chat` | 对话模型 |
| `chunk_size` | 500 | 文本块最大字符数 |
| `temperature` | 0.7 | LLM 随机性 |
| `max_tokens` | 2048 | LLM 最大输出 |

## 评测

```bash
# 运行双模式对比评测
python evaluate.py                    # 全部 20 题
python evaluate.py --questions 1-5    # 指定题目
# 结果输出到 data/eval_results.csv
```

## 依赖

- `openai` — DeepSeek API 调用
- `pymupdf` — PDF 文本提取
- `pdfplumber` — PDF 章节解析
- `chromadb` — 向量存储与检索
- `sentence-transformers` — 本地 Embedding
- `rich` — CLI 彩色输出
- `python-dotenv` — 环境变量加载

## 许可证

MIT License

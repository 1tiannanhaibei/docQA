# DEVLOG — 项目开发技术问题记录

## 2026-05-23 目录重构与 Embedding 选型

| 现象 | 根因 | 解决 |
|------|------|------|
| 目录整理后 `scripts/baseline.py` 报 `ModuleNotFoundError: No module named 'docqa'`，`src/term_bridge.py` 的 `PROJECT_ROOT` 指向了 `src/` 而非项目根目录 | 文件从根目录迁移到子目录后，`Path(__file__).resolve().parent` 少了一层，`sys.path` 未同步更新 | 所有子目录脚本统一改为 `PROJECT_ROOT = Path(__file__).resolve().parent.parent`，并在文件顶部 `sys.path.insert(0, str(PROJECT_ROOT))`；数据输出路径同步从 `data/` 改为 `outputs/` |
| `docqa/pipeline.py` 报 `ImportError: cannot import name 'PDFParser'` | `pdf_parser.py` 从 `docqa/` 迁到 `src/` 后，`pipeline.py` 的 `from .pdf_parser` 相对导入失效 | 改为 `from src.pdf_parser import PDFParser`；迁文件前应先用 `grep` 查所有引用点 |
| HuggingFace 下载 `BAAI/bge-large-zh-v1.5` 报 `WinError 10060` 连接超时 | 国内网络无法直连 `huggingface.co` | 在 `.env` 中加 `HF_ENDPOINT=https://hf-mirror.com`，`config.py` 的 `load_dotenv()` 自动注入 `os.environ`；`embedding_showdown.py` 加了三级 fallback（本地路径 → 缓存检查 → 在线下载），下载失败时跳过 BGE 只跑 GTE 对比 |
| Gradio 上传 PDF 报 `❌ 解析失败: 'PDF' object is not iterable` | `pdfplumber` 0.11.x 不再支持 `for page in pdf` 的直接迭代，必须显式访问 `.pages` 属性 | 修改 `docqa/pdf_chapter_parser.py` 第 90 行：`for page in pdf` → `for page in pdf.pages`；修完后清除 `__pycache__` 并重启 Gradio 服务 |
| `term_bridge.py` 在无 jieba 环境下用 char-ngram fallback 产生无意义 token（如 `定了` `为全` `像诊` `注成`） | 字符 bigram 对中文无词典分词的噪音极高，大量功能字组合被误标为名词 | 替换为微型词典正向最大匹配（FMM）fallback：内置约 200 个教材领域高频词，未命中则标记为未知 `x`；`pip install jieba` 后自动切换回 jieba.posseg 分词 |
| Q9「引言提出了哪些问题？」GTE 原生 Top-1 命中第五章而非第一章 | 短文本 embedding 无法区分"问题"（第一章研究问题）和"核心议题"（第五章挑战），在 768 维空间中余弦距离太近 | 构建 `term_bridge.py`：jieba 分词 + TF-IDF 每章 Top-20 术语 → 原文定位首次出现句子 → `enhance_query()` 检测并注入 `（补充语境：问题即本章提出了三大核心研究问题...）`，将 embedding 向量拉回正确章节；Q9 从 Top-3 修复为 Top-1 |
| `scripts/showdown.py` 中 Q10 从 `✓1` 退化为 `✓3` | term_bridge 对 Q10「总结第五章」注入了来自其他章节的"总结"定义，稀释了第五章的信号 | 属于可控取舍——term_bridge 不做语义消歧，对所有命中术语一视同仁注入；未来可加术语来源章节过滤，只注入与 query 中章节号匹配的定义 |
| 文件迁移后仍报旧错误（`pdf.pages` 改完 Gradio 还报 `not iterable`） | Python `.pyc` 字节码缓存未刷新，Gradio 进程加载了旧版本 | `find . -path '*__pycache__*' -delete` 清除所有缓存后重启服务；CI 流程可加 `--fresh` 或 `PYTHONDONTWRITEBYTECODE=1` 避免 |

## 2026-05-25 GitHub 推送前安全检查

| 现象 | 根因 | 解决 |
|------|------|------|
| GitHub 推送前扫描发现 `.env` 文件中存在真实 DeepSeek API Key（`sk-3cfa...`），虽已被 `.gitignore` 排除不会提交到仓库，但该 Key 在本地明文存储过 | 早期开发时直接将 Key 写在 `.env` 中，未建立定期轮换机制 | 登录 DeepSeek 平台删除旧 Key 并重新生成；更新本地 `.env` 和 CCSwitch 配置；将轮换操作记入 DEVLOG；后续每 3 个月或每次公开代码前强制扫描检查 |

## 经验总结

1. **迁移文件前先 grep 引用点**，列出所有 `import` / `from` 依赖链再动手
2. **子目录脚本统一用 `Path(__file__).resolve().parent.parent` 定位项目根目录**，避免硬编码路径
3. **外部 API / 模型下载必须有 fallback**——网络不通时优雅降级，不阻塞主流程
4. **修完 bug 记得清缓存**：`.pyc`、浏览器缓存、Gradio 热重载都可能让你怀疑修错了
5. **短文本 embedding 的语义混淆是系统性问题**，不能靠换模型根治；term_bridge 这种零训练、零侵入的桥接层是性价比最高的解法

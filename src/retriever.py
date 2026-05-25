"""src/retriever.py —— 章节检索器

负责书籍加载、章节切换、KG 路由和上下文组装。
对应原 app_v3.py 中的 Step 1-2 和数据管理部分。
"""

import json
import time
from pathlib import Path
from openai import OpenAI


class ChapterRetriever:
    """知识图谱增强的章节检索器。"""

    def __init__(self, parsed_dir: str | Path = "data/parsed"):
        from docqa.config import get_config
        cfg = get_config()
        self._client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
        self._parsed_dir = Path(parsed_dir)

        self._books: dict[str, dict] = {}
        self._graphs: dict[str, dict] = {}
        self._chapter_texts: dict[str, str] = {}
        self._current_book: str | None = None

        self._load_all_books()

    # ── 公共 API ──

    def list_books(self) -> list[str]:
        return list(self._books.keys())

    @property
    def current_book(self) -> str | None:
        return self._current_book

    def switch_book(self, book_name: str) -> bool:
        if book_name not in self._books:
            print(f"书籍不存在: {book_name}")
            return False

        self._current_book = book_name
        self._chapter_texts = {}

        book_dir = self._parsed_dir / book_name
        for ch in self._books[book_name]["chapters"]:
            ch_file = book_dir / ch["file"]
            if ch_file.exists():
                self._chapter_texts[ch["title"]] = ch_file.read_text(encoding="utf-8")

        graph_path = book_dir / "knowledge_graph.json"
        if graph_path.exists():
            self._graphs[book_name] = json.loads(graph_path.read_text(encoding="utf-8"))
        else:
            self._graphs[book_name] = {}

        g = self._graphs.get(book_name, {})
        print(f"已切换到: {book_name}")
        print(f"  章节: {len(self._chapter_texts)} | "
              f"KG 概念: {g.get('concept_count', 0)} | "
              f"KG 关系: {g.get('relation_count', 0)}")
        return True

    def show_graph_summary(self):
        if not self._current_book:
            print("请先选择一本书。")
            return

        graph = self._graphs.get(self._current_book, {})
        if not graph:
            print("知识图谱不存在，请先运行预处理。")
            return

        print(f"\n  《{self._current_book}》知识图谱摘要")
        print(f"  生成时间: {graph.get('generated_at', '未知')}")
        print(f"  核心概念: {graph.get('concept_count', 0)} 个")
        print(f"  概念关系: {graph.get('relation_count', 0)} 条\n")

        concepts = graph.get("concepts", [])[:10]
        print("  [概念列表（前10）]")
        for c in concepts:
            print(f"    - {c['name']}: {c['definition']}")
        relations = graph.get("relations", [])[:5]
        if relations:
            print("\n  [关系示例（前5）]")
            for r in relations:
                print(f"    {r[0]} → {r[1]} → {r[2]}")
        print()

    def route_question(self, question: str) -> dict:
        """Step 1: 用 KG 判断问题关联的概念和章节。"""
        graph = self._graphs.get(self._current_book, {})
        if not graph:
            return {"concepts": [], "chapters": []}

        kg_summary = {
            "concepts": graph.get("concepts", []),
            "relations": graph.get("relations", [])[:30],
        }

        prompt = (
            "请根据以下知识图谱，判断用户问题最可能关联哪些核心概念和章节。\n\n"
            f"知识图谱:\n{json.dumps(kg_summary, ensure_ascii=False, indent=2)}\n\n"
            f"用户问题: {question}\n\n"
            '请返回 JSON: {{"concepts": ["概念1", "概念2"], "chapters": ["章节标题1", "章节标题2"]}}\n'
            "章节标题必须严格匹配图谱中的标题。最多返回 3 个相关章节。"
        )

        resp = self._client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=500,
            response_format={"type": "json_object"},
        )

        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1] if "```" in raw else raw
            if raw.startswith("json"):
                raw = raw[4:]

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"concepts": [], "chapters": []}

    def build_context(self, chapter_titles: list[str]) -> str:
        """Step 2: 加载匹配章节的全文。"""
        parts = []
        for title in chapter_titles:
            text = self._chapter_texts.get(title)
            if text:
                parts.append(f"=== {title} ===\n{text}")
            else:
                for key, val in self._chapter_texts.items():
                    if title in key or key in title:
                        parts.append(f"=== {key} ===\n{val}")
                        break

        if not parts:
            for title, text in list(self._chapter_texts.items())[:3]:
                parts.append(f"=== {title} ===\n{text}")

        return "\n\n".join(parts)

    def rebuild_graph(self):
        if not self._current_book:
            print("请先选择一本书。")
            return

        from src.preprocess import KnowledgeGraphBuilder
        builder = KnowledgeGraphBuilder(parsed_dir=self._parsed_dir)
        builder.build(self._current_book)
        self.switch_book(self._current_book)

    # ── 内部方法 ──

    def _load_all_books(self):
        if not self._parsed_dir.exists():
            return
        for book_dir in sorted(self._parsed_dir.iterdir()):
            if not book_dir.is_dir():
                continue
            idx_path = book_dir / "book_index.json"
            if idx_path.exists():
                self._books[book_dir.name] = json.loads(
                    idx_path.read_text(encoding="utf-8")
                )

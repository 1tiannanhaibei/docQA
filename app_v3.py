"""app_v3.py —— 知识图谱增强问答

四步问答流程：
  Step 1: 图谱路由 —— 问题 + KG → 相关概念 + 章节
  Step 2: 上下文组装 —— 加载匹配章节全文
  Step 3: 带来源的回答 —— 强制标注出处
  Step 4: 二次验证 —— 严格基于原文修正

启动时自动检测 knowledge_graph.json 是否存在，缺失则先运行预处理。

用法:
    python app_v3.py
"""

import json
import re
import sys
import time
from pathlib import Path
from openai import OpenAI

PARED_DIR = Path("data/parsed")

MENU = """
╔══════════════════════════════╗
║   DocQA v3 — 图谱增强问答   ║
╠══════════════════════════════╣
║  1. 提问                    ║
║  2. 切换书籍                ║
║  3. 查看知识图谱摘要        ║
║  4. 重建知识图谱            ║
║  5. 退出                    ║
╚══════════════════════════════╝
请输入选项 [1-5]: """


class KGEnhancedQA:
    """知识图谱增强问答管理器。"""

    def __init__(self, parsed_dir: str | Path | None = None):
        from docqa.config import get_config
        cfg = get_config()
        self._client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
        self._parsed_dir = Path(parsed_dir) if parsed_dir else PARED_DIR

        self._books: dict[str, dict] = {}       # {book_name: book_index}
        self._graphs: dict[str, dict] = {}       # {book_name: knowledge_graph}
        self._chapter_texts: dict[str, str] = {} # {full_title: text}
        self._current_book: str | None = None
        self._history: list[dict] = []

        self._load_all_books()

    # ---- 公共 API ----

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
        self._history = []

        # 加载章节文本
        book_dir = self._parsed_dir / book_name
        for ch in self._books[book_name]["chapters"]:
            ch_file = book_dir / ch["file"]
            if ch_file.exists():
                self._chapter_texts[ch["title"]] = ch_file.read_text(encoding="utf-8")

        # 加载知识图谱
        graph_path = book_dir / "knowledge_graph.json"
        if graph_path.exists():
            self._graphs[book_name] = json.loads(graph_path.read_text(encoding="utf-8"))
        else:
            self._graphs[book_name] = {}

        print(f"已切换到: {book_name}")
        g = self._graphs.get(book_name, {})
        print(f"  章节: {len(self._chapter_texts)} | "
              f"KG 概念: {g.get('concept_count', 0)} | "
              f"KG 关系: {g.get('relation_count', 0)}")
        return True

    def show_graph_summary(self):
        """打印当前书籍的知识图谱摘要。"""
        if not self._current_book:
            print("请先选择一本书。")
            return

        graph = self._graphs.get(self._current_book, {})
        if not graph:
            print("知识图谱不存在，请先运行预处理（选项 4）。")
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

    def ask(self, question: str) -> str:
        """图谱增强问答主流程。"""
        if not self._current_book:
            return "请先选择一本书（输入 2 切换书籍）。"

        graph = self._graphs.get(self._current_book, {})
        if not graph:
            return "当前书籍无知识图谱。请选择选项 4 构建图谱。"

        step_times = {}

        # ── Step 1: 图谱路由 ──
        t0 = time.time()
        route_result = self._route_question(question, graph)
        step_times["1.路由"] = time.time() - t0

        matched_chapters = route_result.get("chapters", [])
        matched_concepts = route_result.get("concepts", [])
        print(f"  [路由] 匹配概念: {matched_concepts}")
        print(f"  [路由] 匹配章节: {matched_chapters}")

        # ── Step 2: 上下文组装 ──
        t0 = time.time()
        context = self._build_context(matched_chapters)
        step_times["2.组装"] = time.time() - t0
        print(f"  [组装] 上下文长度: {len(context)} 字符")

        # ── Step 3: 带来源的回答 ──
        t0 = time.time()
        draft_answer = self._generate_with_citations(context, question)
        step_times["3.回答"] = time.time() - t0

        # ── Step 4: 二次验证 ──
        t0 = time.time()
        final_answer = self._verify_answer(draft_answer, context, question)
        step_times["4.验证"] = time.time() - t0

        # 日志
        total = sum(step_times.values())
        print(f"  [耗时] {' | '.join(f'{k}:{v:.1f}s' for k,v in step_times.items())} | 总计:{total:.1f}s")

        # 保存历史
        self._history.append({"role": "user", "content": question})
        self._history.append({"role": "assistant", "content": final_answer})
        if len(self._history) > 10:
            self._history = self._history[-10:]

        return final_answer

    def rebuild_graph(self):
        """重建当前书籍的知识图谱。"""
        if not self._current_book:
            print("请先选择一本书。")
            return

        from src.preprocess import KnowledgeGraphBuilder
        builder = KnowledgeGraphBuilder(parsed_dir=self._parsed_dir)
        builder.build(self._current_book)

        # 重新加载
        self.switch_book(self._current_book)

    # ---- 内部方法 ----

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

    def _route_question(self, question: str, graph: dict) -> dict:
        """Step 1: 用 KG 判断问题关联的概念和章节。"""
        # 构建精简的 KG 摘要（避免 token 过多）
        kg_summary = {
            "concepts": graph.get("concepts", []),
            "relations": graph.get("relations", [])[:30],  # 最多 30 条关系
        }
        kg_json = json.dumps(kg_summary, ensure_ascii=False, indent=2)

        prompt = (
            "请根据以下知识图谱，判断用户问题最可能关联哪些核心概念和章节。\n\n"
            f"知识图谱:\n{kg_json}\n\n"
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

    def _build_context(self, chapter_titles: list[str]) -> str:
        """Step 2: 加载匹配章节的全文。"""
        parts = []
        for title in chapter_titles:
            text = self._chapter_texts.get(title)
            if text:
                parts.append(f"=== {title} ===\n{text}")
            else:
                # 模糊匹配
                for key, val in self._chapter_texts.items():
                    if title in key or key in title:
                        parts.append(f"=== {key} ===\n{val}")
                        break

        if not parts:
            # 回退：使用前 3 章
            for title, text in list(self._chapter_texts.items())[:3]:
                parts.append(f"=== {title} ===\n{text}")

        return "\n\n".join(parts)

    def _generate_with_citations(self, context: str, question: str) -> str:
        """Step 3: 基于上下文回答问题，强制标注来源。"""
        prompt = (
            "你是一个严谨的教材问答助手。请严格基于以下章节原文回答用户问题。\n\n"
            "规则:\n"
            "1. 每个观点都必须能在原文中找到依据\n"
            "2. 回答末尾必须标注来源，格式: [来源：第X章 第Y段]\n"
            "3. 如果原文不足以回答某个方面，请明确说明\n"
            "4. 不要使用外部知识，只使用提供的章节内容\n\n"
            f"章节内容:\n{context}\n\n"
            f"用户问题: {question}"
        )

        resp = self._client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=2048,
        )
        return resp.choices[0].message.content

    def _verify_answer(
        self, draft_answer: str, context: str, question: str
    ) -> str:
        """Step 4: 二次验证 —— 确保回答严格基于原文。"""
        prompt = (
            "你是一位严格的学术审稿人。请检查以下回答是否严格基于原文内容。\n\n"
            f"用户问题: {question}\n\n"
            f"原文内容:\n{context}\n\n"
            f"待审回答:\n{draft_answer}\n\n"
            "检查要点:\n"
            "1. 回答中的每个观点是否可在原文中找到确切依据？\n"
            "2. 是否有引用超出原文范围的任何外部知识？\n"
            "3. 来源标注是否正确？\n\n"
            "请修正以下问题:\n"
            "- 删除或重写任何超出原文范围的内容\n"
            "- 修正错误的来源标注\n"
            "- 补充遗漏的来源标注\n\n"
            "输出修正后的最终回答。如果原回答完全正确，直接输出原回答。"
        )

        resp = self._client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=2048,
        )
        return resp.choices[0].message.content


# ---- 交互菜单 ----

def ensure_kg_exists(parsed_dir: Path):
    """检查并构建缺失的知识图谱。"""
    from preprocess import KnowledgeGraphBuilder

    needs_build = []
    for book_dir in sorted(parsed_dir.iterdir()):
        if book_dir.is_dir() and (book_dir / "book_index.json").exists():
            if not (book_dir / "knowledge_graph.json").exists():
                needs_build.append(book_dir.name)

    if not needs_build:
        return

    print(f"\n检测到 {len(needs_build)} 本书缺少知识图谱: {', '.join(needs_build)}")
    print("正在构建...\n")

    builder = KnowledgeGraphBuilder(parsed_dir=parsed_dir)
    for name in needs_build:
        builder.build(name)

    print("\n知识图谱构建完毕！\n")


def main():
    if not PARED_DIR.exists():
        print("data/parsed/ 目录不存在。请先运行 pdf_chapter_parser 解析 PDF。")
        sys.exit(1)

    # 启动预处理
    ensure_kg_exists(PARED_DIR)

    qa = KGEnhancedQA()

    books = qa.list_books()
    if not books:
        print("未找到已解析的书籍。")
        print("请先将 .pdf 教材放入 data/ 目录，运行 pdf_chapter_parser 解析。")
        sys.exit(1)

    if books:
        qa.switch_book(books[0])

    while True:
        print(MENU)
        try:
            choice = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if choice == "1":
            question = input("\n请输入问题:\n> ").strip()
            if not question:
                continue
            print("\n思考中...\n")
            answer = qa.ask(question)
            print(f"\n{answer}\n")

        elif choice == "2":
            books = qa.list_books()
            if not books:
                print("没有可用的书籍。\n")
                continue
            print("\n可用书籍:")
            for i, name in enumerate(books, 1):
                marker = " ← 当前" if name == qa.current_book else ""
                print(f"  {i}. {name}{marker}")
            sel = input("\n输入编号或书名: ").strip()
            try:
                idx = int(sel) - 1
                if 0 <= idx < len(books):
                    qa.switch_book(books[idx])
            except ValueError:
                qa.switch_book(sel)
            print()

        elif choice == "3":
            qa.show_graph_summary()

        elif choice == "4":
            print("\n正在重建知识图谱...")
            qa.rebuild_graph()
            print()

        elif choice == "5":
            print("再见！")
            break

        else:
            print("无效选项，请输入 1-5。\n")


if __name__ == "__main__":
    main()

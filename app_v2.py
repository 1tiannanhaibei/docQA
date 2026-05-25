"""app_v2.py —— 多书籍智能问答

功能：
- 多轮对话：保留最近 5 轮 Q&A 上下文
- 书籍切换：支持多本书之间切换
- 章节索引：查看当前书籍的章节摘要
- 智能匹配：自动选择最相关的 3 个章节回答

用法：
    python app_v2.py
"""

import json
from pathlib import Path
from openai import OpenAI

PARED_DIR = Path("data/parsed")

MENU = """
╔══════════════════════════╗
║     DocQA v2 — 智能问答  ║
╠══════════════════════════╣
║  1. 提问                 ║
║  2. 切换书籍             ║
║  3. 查看章节索引         ║
║  4. 重新解析 PDF         ║
║  5. 退出                 ║
╚══════════════════════════╝
请输入选项 [1-5]: """


class BookQA:
    """多书籍问答管理器。"""

    def __init__(self, parsed_dir: str | Path | None = None):
        from docqa.config import get_config
        cfg = get_config()
        self._client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
        self._parsed_dir = Path(parsed_dir) if parsed_dir else PARED_DIR

        self._books: dict[str, dict] = {}       # {book_name: book_index}
        self._current_book: str | None = None    # 当前选中的书名
        self._chapters: dict[str, str] = {}      # {filename: full_text}
        self._history: list[dict] = []           # 最近 5 轮对话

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
        self._load_chapters(book_name)
        self._history = []
        print(f"已切换到: {book_name}")
        return True

    def show_index(self) -> None:
        if not self._current_book:
            print("请先选择一本书。")
            return

        book = self._books[self._current_book]
        print(f"\n  《{self._current_book}》章节索引")
        print(f"  共 {book['total_chapters']} 章\n")
        for ch in book["chapters"]:
            print(f"  [{ch['file']}] {ch['title']}")
            print(f"    页码: {ch['page']} | {ch['summary']}")
        print()

    def ask(self, question: str) -> str:
        if not self._current_book:
            return "请先选择一本书（输入 2 切换书籍）。"

        book = self._books[self._current_book]

        # 1) 匹配最相关 3 个章节
        top_chapters = self._match_chapters(question, book["chapters"])
        context = self._build_context(top_chapters)

        # 2) 构建消息（系统提示 + 上下文 + 历史 + 当前问题）
        messages = [{
            "role": "system",
            "content": (
                "你是一个专业的教材问答助手。请根据提供的章节内容回答用户问题。"
                "如果内容不足以回答，请明确告知。回答简洁准确，使用中文。"
            ),
        }]

        # 注入最近 5 轮对话历史
        for h in self._history[-10:]:  # 5 轮 = 10 条消息 (5 user + 5 assistant)
            messages.append(h)

        messages.append({
            "role": "user",
            "content": f"参考章节：\n{context}\n\n问题：{question}",
        })

        # 3) 调用 API
        resp = self._client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            temperature=0.7,
            max_tokens=2048,
        )

        answer = resp.choices[0].message.content

        # 4) 保存历史
        self._history.append({"role": "user", "content": question})
        self._history.append({"role": "assistant", "content": answer})
        # 只保留最近 5 轮
        if len(self._history) > 10:
            self._history = self._history[-10:]

        return answer

    def reparse_pdfs(self):
        """重新解析 data/ 下所有 PDF。"""
        from docqa.pdf_chapter_parser import PDFChapterParser
        parser = PDFChapterParser()
        results = parser.process_all()
        if not results:
            print("data/ 目录下未找到 PDF 文件。")
            return
        print(f"解析完成，共处理 {len(results)} 本书。")
        self._books = {}
        self._chapters = {}
        self._current_book = None
        self._history = []
        self._load_all_books()

    # ---- 内部方法 ----

    def _load_all_books(self):
        if not self._parsed_dir.exists():
            return
        for book_dir in sorted(self._parsed_dir.iterdir()):
            if not book_dir.is_dir():
                continue
            index_path = book_dir / "book_index.json"
            if index_path.exists():
                book_name = book_dir.name
                self._books[book_name] = json.loads(
                    index_path.read_text(encoding="utf-8")
                )

    def _load_chapters(self, book_name: str):
        self._chapters = {}
        book_dir = self._parsed_dir / book_name
        for txt_file in sorted(book_dir.glob("*.txt")):
            self._chapters[txt_file.name] = txt_file.read_text(encoding="utf-8")

    def _match_chapters(
        self, question: str, chapters: list[dict]
    ) -> list[dict]:
        """用 DeepSeek 做语义匹配，返回最相关 3 个章节。

        策略：将章节摘要列表发给模型，让模型选出最相关的 3 个。
        """
        if len(chapters) <= 3:
            return chapters

        # 构建摘要列表
        summary_lines = []
        for i, ch in enumerate(chapters):
            summary_lines.append(f"[{i}] {ch['title']}: {ch['summary']}")

        prompt = (
            f"用户问题：{question}\n\n"
            f"章节摘要列表：\n" + "\n".join(summary_lines) + "\n\n"
            "请选出与问题最相关的 3 个章节，只返回章节编号（用逗号分隔，如 0,2,5），不要其他内容。"
        )

        resp = self._client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=20,
        )

        try:
            idxs = [int(x.strip()) for x in resp.choices[0].message.content.split(",")]
            idxs = [i for i in idxs if 0 <= i < len(chapters)][:3]
            if not idxs:
                return chapters[:3]
            return [chapters[i] for i in idxs]
        except (ValueError, AttributeError):
            return chapters[:3]

    def _build_context(self, chapters: list[dict]) -> str:
        parts = []
        for ch in chapters:
            filename = ch.get("file", "")
            text = self._chapters.get(filename, "")
            if not text:
                text = ch.get("text", "")
            parts.append(f"--- {ch['title']} ({filename}) ---\n{text}")
        return "\n\n".join(parts)


# ---- 交互菜单 ----

def main():
    qa = BookQA()

    # 自动选择第一本书
    books = qa.list_books()
    if not books:
        print("未找到已解析的书籍。")
        print("请先将 .pdf 教材放入 data/ 目录，然后选择「重新解析 PDF」。")
        qa.reparse_pdfs()
        books = qa.list_books()
        if not books:
            print("仍然没有找到 PDF，请检查 data/ 目录。")
            return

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
            # 提问
            question = input("\n请输入问题:\n> ").strip()
            if not question:
                continue
            print("\n思考中...\n")
            answer = qa.ask(question)
            print(answer)
            print()

        elif choice == "2":
            # 切换书籍
            books = qa.list_books()
            if not books:
                print("没有可用的书籍。请先解析 PDF。\n")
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
            # 查看章节索引
            qa.show_index()

        elif choice == "4":
            # 重新解析 PDF
            print("\n正在解析 data/ 下的 PDF...")
            qa.reparse_pdfs()
            books = qa.list_books()
            if books:
                qa.switch_book(books[0])
            print()

        elif choice == "5":
            print("再见！")
            break

        else:
            print("无效选项，请输入 1-5。\n")


if __name__ == "__main__":
    main()

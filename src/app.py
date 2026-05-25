"""src/app.py —— DocQA 主入口

KG 增强问答的交互式命令行界面。
基于 src.retriever 做章节检索，src.agent 做答案生成与验证。

用法:
    python src/app.py
"""

import sys
import time
from pathlib import Path

# 确保项目根目录在 sys.path 中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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


def ensure_kg_exists(parsed_dir: Path):
    """检查并构建缺失的知识图谱。"""
    from src.preprocess import KnowledgeGraphBuilder

    needs_build = []
    if parsed_dir.exists():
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

    from src.retriever import ChapterRetriever
    from src.agent import QAAgent

    retriever = ChapterRetriever(parsed_dir=PARED_DIR)
    agent = QAAgent()

    books = retriever.list_books()
    if not books:
        print("未找到已解析的书籍。")
        print("请先将 .pdf 教材放入 data/ 目录，运行 pdf_chapter_parser 解析。")
        sys.exit(1)

    if books:
        retriever.switch_book(books[0])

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

            t0 = time.time()
            route_result = retriever.route_question(question)
            matched_chapters = route_result.get("chapters", [])
            matched_concepts = route_result.get("concepts", [])
            print(f"  [路由] 匹配概念: {matched_concepts}")
            print(f"  [路由] 匹配章节: {matched_chapters}")

            context = retriever.build_context(matched_chapters)
            print(f"  [组装] 上下文长度: {len(context)} 字符")

            answer = agent.ask(question, context)
            elapsed = time.time() - t0
            print(f"  [耗时] {elapsed:.1f}s")
            print(f"\n{answer}\n")

        elif choice == "2":
            books = retriever.list_books()
            if not books:
                print("没有可用的书籍。\n")
                continue
            print("\n可用书籍:")
            for i, name in enumerate(books, 1):
                marker = " ← 当前" if name == retriever.current_book else ""
                print(f"  {i}. {name}{marker}")
            sel = input("\n输入编号或书名: ").strip()
            try:
                idx = int(sel) - 1
                if 0 <= idx < len(books):
                    retriever.switch_book(books[idx])
            except ValueError:
                retriever.switch_book(sel)
            print()

        elif choice == "3":
            retriever.show_graph_summary()

        elif choice == "4":
            print("\n正在重建知识图谱...")
            retriever.rebuild_graph()
            print()

        elif choice == "5":
            print("再见！")
            break

        else:
            print("无效选项，请输入 1-5。\n")


if __name__ == "__main__":
    main()

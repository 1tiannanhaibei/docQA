"""preprocess.py —— 知识图谱预处理

拼接全书所有章节，调用 DeepSeek-V4 长上下文能力，
抽取核心概念和概念间关系，生成 knowledge_graph.json。

用法:
    python preprocess.py                    # 处理 data/parsed/ 下所有书籍
    python preprocess.py --book 算法导论     # 处理指定书籍
"""

import json
import sys
import time
from pathlib import Path
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PARED_DIR = Path("data/parsed")

PROMPT_TEMPLATE = """你是一位知识图谱专家。请分析以下整本书的内容，输出一个 JSON 格式的知识图谱。

输出 JSON 结构要求:
{{
  "concepts": [
    {{
      "name": "概念名称",
      "definition": "一句话定义（不超过50字）",
      "chapters": ["出现该概念的章节标题"]
    }}
  ],
  "relations": [
    ["概念A名称", "关系描述（如：是...的基础、用于...、包含...）", "概念B名称"]
  ]
}}

要求:
1. 提取 20-50 个核心概念（数量视书籍内容而定）
2. 每个概念给出简洁定义和出现的章节
3. 概念间关系至少 10 条，用三元组形式
4. 章节标题必须严格匹配列表中的标题

全书章节列表:
{chapter_titles}

全书内容:
{full_text}

请严格输出 JSON 对象，不要包含 markdown 代码块标记（不要 ```json），直接以 {{ 开头。"""


class KnowledgeGraphBuilder:
    """知识图谱构建器。"""

    def __init__(self, parsed_dir: str | Path | None = None):
        from docqa.config import get_config
        cfg = get_config()
        self._parsed_dir = Path(parsed_dir) if parsed_dir else PARED_DIR
        self._client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)

    def list_books(self) -> list[str]:
        """返回已解析的书籍列表。"""
        if not self._parsed_dir.exists():
            return []
        return sorted(
            d.name for d in self._parsed_dir.iterdir()
            if d.is_dir() and (d / "book_index.json").exists()
        )

    def build_all(self) -> dict[str, dict]:
        """为所有书籍构建知识图谱。"""
        results = {}
        for book_name in self.list_books():
            try:
                results[book_name] = self.build(book_name)
            except Exception as e:
                print(f"  [错误] {book_name}: {e}")
        return results

    def build(self, book_name: str) -> dict:
        """为指定书籍构建知识图谱。

        Returns:
            知识图谱 dict
        """
        print(f"\n{'='*60}")
        print(f"构建知识图谱: {book_name}")

        # 1. 读取章节
        book_dir = self._parsed_dir / book_name
        index_path = book_dir / "book_index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"索引文件不存在: {index_path}")

        book_index = json.loads(index_path.read_text(encoding="utf-8"))
        chapters = book_index["chapters"]

        chapter_texts = {}
        chapter_titles = []
        for ch in chapters:
            ch_file = book_dir / ch["file"]
            if ch_file.exists():
                chapter_texts[ch["title"]] = ch_file.read_text(encoding="utf-8")
                chapter_titles.append(ch["title"])

        # 2. 拼接全书文本
        full_text_parts = []
        for title, text in chapter_texts.items():
            full_text_parts.append(f"=== {title} ===\n{text}")
        full_text = "\n\n".join(full_text_parts)

        total_chars = len(full_text)
        print(f"  全书 {len(chapters)} 章, 共 {total_chars} 字符")

        if total_chars > 100000:
            print(f"  [警告] 文本较长 ({total_chars} 字符)，API 调用可能较慢")

        # 3. 调用 DeepSeek 抽取 KG
        print(f"  正在调用 DeepSeek-V4 抽取知识图谱...")
        start_time = time.time()

        graph = self._extract_graph(full_text, chapter_titles)

        elapsed = time.time() - start_time
        print(f"  抽取完成 ({elapsed:.1f}s)")
        print(f"  概念: {len(graph.get('concepts', []))} 个")
        print(f"  关系: {len(graph.get('relations', []))} 条")

        # 4. 保存
        graph["book_name"] = book_name
        graph["chapter_count"] = len(chapters)
        graph["concept_count"] = len(graph.get("concepts", []))
        graph["relation_count"] = len(graph.get("relations", []))
        graph["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        self._save_graph(book_name, graph)
        return graph

    # ---- 内部方法 ----

    def _extract_graph(self, full_text: str, chapter_titles: list[str]) -> dict:
        """调用 DeepSeek API 抽取知识图谱 JSON。"""
        prompt = PROMPT_TEMPLATE.format(
            chapter_titles="\n".join(f"- {t}" for t in chapter_titles),
            full_text=full_text,
        )

        resp = self._client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "你是一个知识图谱构建专家。你只输出有效的 JSON 对象，绝不包含 markdown 包装。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=16000,
            response_format={"type": "json_object"},
        )

        raw = resp.choices[0].message.content.strip()

        # 容错：去除可能的 markdown 包装
        if raw.startswith("```"):
            lines = raw.split("\n")
            lines = [l for l in lines if not l.startswith("```")]
            raw = "\n".join(lines)

        return json.loads(raw)

    def _save_graph(self, book_name: str, graph: dict):
        """保存知识图谱 JSON。"""
        graph_path = self._parsed_dir / book_name / "knowledge_graph.json"
        graph_path.write_text(
            json.dumps(graph, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  已保存: {graph_path}")


# ---- CLI ----

def main():
    import argparse

    ap = argparse.ArgumentParser(description="知识图谱预处理")
    ap.add_argument("--book", type=str, default=None, help="指定书籍名（默认处理全部）")
    ap.add_argument("--parsed-dir", type=str, default=None, help="parsed 目录路径")
    args = ap.parse_args()

    parsed_dir = Path(args.parsed_dir) if args.parsed_dir else PARED_DIR
    builder = KnowledgeGraphBuilder(parsed_dir=parsed_dir)

    books = builder.list_books()
    if not books:
        print("未找到已解析的书籍。请先运行 pdf_chapter_parser。")
        sys.exit(1)

    print(f"找到 {len(books)} 本书: {', '.join(books)}")

    if args.book:
        if args.book not in books:
            print(f"书籍不存在: {args.book}")
            print(f"可用书籍: {', '.join(books)}")
            sys.exit(1)
        builder.build(args.book)
    else:
        builder.build_all()

    print("\n全部完成！")


if __name__ == "__main__":
    main()

"""PDF 章节解析模块 —— 将教材 PDF 按章节拆分为 txt 并生成索引。

用法：
    python -m docqa.pdf_chapter_parser          # 处理 data/ 下所有 PDF
    python -m docqa.pdf_chapter_parser foo.pdf  # 处理指定 PDF
"""

import json
import re
import sys
from pathlib import Path
from openai import OpenAI

# 章节检测正则（按优先级排列）
CHAPTER_PATTERNS = [
    (re.compile(r"第[一二三四五六七八九十百千\d]+章\s*.*"), "chapter_cn"),
    (re.compile(r"Chapter\s+\d+.*"), "chapter_en"),
    (re.compile(r"第[一二三四五六七八九十百千\d]+节\s*.*"), "section_cn"),
]


class PDFChapterParser:
    """扫描 data/ 下 PDF，按章节拆分并生成索引。"""

    def __init__(
        self,
        pdf_dir: str = "data",
        output_dir: str = "data/parsed",
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com",
    ):
        self.pdf_dir = Path(pdf_dir)
        self.output_dir = Path(output_dir)

        # 加载 .env 或使用传入的 key
        if api_key is None:
            from docqa.config import get_config
            api_key = get_config().api_key

        self._client = OpenAI(api_key=api_key, base_url=base_url)

    # ---- 公共 API ----

    def scan_pdfs(self) -> list[Path]:
        """返回 data/ 下所有 .pdf 文件路径。"""
        if not self.pdf_dir.exists():
            return []
        return sorted(self.pdf_dir.glob("*.pdf"))

    def process_all(self) -> list[dict]:
        """处理所有 PDF，返回每本书的索引信息。"""
        results = []
        for pdf_path in self.scan_pdfs():
            result = self.process_one(pdf_path)
            results.append(result)
        return results

    def process_one(self, pdf_path: str | Path) -> dict:
        """处理单个 PDF，返回 book_index 内容。"""
        pdf_path = Path(pdf_path)
        book_name = pdf_path.stem
        print(f"\n{'='*60}")
        print(f"解析: {pdf_path.name}")

        chapters = self.extract_chapters(pdf_path)
        print(f"  检测到 {len(chapters)} 个章节")

        self.save_chapters(book_name, chapters)

        book_index = self.build_index(book_name, chapters)
        index_path = self.output_dir / book_name / "book_index.json"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(
            json.dumps(book_index, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  索引已保存: {index_path}")
        return book_index

    def extract_chapters(self, pdf_path: Path) -> list[dict]:
        """从 PDF 提取章节列表。

        Returns:
            [{"title": str, "page": int, "text": str}, ...]
        """
        import pdfplumber

        full_text_pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                full_text_pages.append(text or "")

        # 在页面文本流中定位章节边界
        chapters = []
        current_title = "前言"
        current_start_page = 1
        current_lines: list[str] = []

        for page_idx, page_text in enumerate(full_text_pages):
            page_num = page_idx + 1
            lines = page_text.split("\n")

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                match = self._match_chapter(line)
                if match:
                    # 保存上一章节
                    if current_lines:
                        chapters.append({
                            "title": current_title,
                            "page": current_start_page,
                            "text": "\n".join(current_lines),
                        })
                    current_title = line
                    current_start_page = page_num
                    current_lines = []
                else:
                    current_lines.append(line)

        # 最后一个章节
        if current_lines:
            chapters.append({
                "title": current_title,
                "page": current_start_page,
                "text": "\n".join(current_lines),
            })

        # 若未检测到章节，整本书作为一个章节
        if not chapters:
            full_text = "\n".join(full_text_pages)
            if full_text.strip():
                chapters = [{"title": "全文", "page": 1, "text": full_text.strip()}]

        return chapters

    def generate_summary(self, text: str, max_length: int = 500) -> str:
        """调用 DeepSeek API 生成章节一句话摘要。"""
        prompt = (
            "请用一句话总结以下章节内容（不超过50字）：\n\n"
            f"{text[:max_length]}"
        )
        resp = self._client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=100,
        )
        return resp.choices[0].message.content.strip()

    def save_chapters(self, book_name: str, chapters: list[dict]) -> None:
        """将章节文本保存为 chapter_XX.txt。"""
        book_dir = self.output_dir / book_name
        book_dir.mkdir(parents=True, exist_ok=True)

        for i, ch in enumerate(chapters, 1):
            filename = f"chapter_{i:02d}.txt"
            filepath = book_dir / filename
            filepath.write_text(ch["text"], encoding="utf-8")
        print(f"  已保存 {len(chapters)} 个 .txt 到 {book_dir}")

    def build_index(self, book_name: str, chapters: list[dict]) -> dict:
        """生成 book_index.json 数据结构。"""
        entries = []
        for i, ch in enumerate(chapters, 1):
            print(f"  生成摘要: {ch['title']} ...")
            summary = self.generate_summary(ch["text"])
            entries.append({
                "file": f"chapter_{i:02d}.txt",
                "title": ch["title"],
                "page": ch["page"],
                "summary": summary,
            })

        return {
            "book_name": book_name,
            "total_chapters": len(entries),
            "chapters": entries,
        }

    # ---- 内部方法 ----

    def _match_chapter(self, line: str) -> bool:
        for pattern, _ in CHAPTER_PATTERNS:
            if pattern.match(line):
                return True
        return False


# ---- CLI 入口 ----

def main():
    parser = PDFChapterParser()

    if len(sys.argv) > 1:
        # 指定 PDF 文件
        pdf_path = Path(sys.argv[1])
        if not pdf_path.exists():
            print(f"文件不存在: {pdf_path}")
            sys.exit(1)
        parser.process_one(pdf_path)
    else:
        # 扫描 data/ 下所有 PDF
        pdfs = parser.scan_pdfs()
        if not pdfs:
            print("data/ 目录下未找到 PDF 文件")
            print("请将 .pdf 教材放入 data/ 文件夹后重新运行")
            sys.exit(0)
        print(f"找到 {len(pdfs)} 个 PDF 文件")
        for pdf in pdfs:
            parser.process_one(pdf)

    print(f"\n全部完成！解析结果在 data/parsed/ 目录下")


if __name__ == "__main__":
    main()

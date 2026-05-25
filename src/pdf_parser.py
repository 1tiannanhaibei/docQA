import fitz  # PyMuPDF


class PDFParser:
    """PDF 文档解析器，基于 PyMuPDF。"""

    def __init__(self, filepath: str):
        self.filepath = filepath
        self._doc = fitz.open(filepath)

    @property
    def page_count(self) -> int:
        return len(self._doc)

    def parse(self) -> str:
        """提取 PDF 全文，页间用换行分隔。"""
        texts = []
        for page in self._doc:
            text = page.get_text()
            if text.strip():
                texts.append(text.strip())
        return "\n\n".join(texts)

    def parse_with_pages(self) -> list[dict]:
        """按页提取，返回包含页码和文本的列表。"""
        result = []
        for i, page in enumerate(self._doc):
            text = page.get_text()
            if text.strip():
                result.append({"page": i + 1, "text": text.strip()})
        return result

    def close(self):
        self._doc.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

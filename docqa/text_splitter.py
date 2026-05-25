import re
from .config import get_config


class TextSplitter:
    """段落优先的中英文文本分割器。

    分割策略：双换行 → 单换行 → 句子边界 → 字符截断（兜底）。
    """

    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None):
        cfg = get_config()
        self.chunk_size = chunk_size or cfg.chunk_size
        self.chunk_overlap = chunk_overlap or cfg.chunk_overlap

    def split(self, text: str) -> list[str]:
        return self._split_text(text)

    def split_with_metadata(self, pages: list[dict]) -> list[dict]:
        """按页分割并保留页码元数据。

        Returns:
            [{"text": str, "page": int}, ...]
        """
        chunks = []
        for page_info in pages:
            page_num = page_info["page"]
            page_text = page_info["text"]
            for chunk_text in self._split_text(page_text):
                chunks.append({"text": chunk_text, "page": page_num})
        return chunks

    def _split_text(self, text: str) -> list[str]:
        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)

            if end < text_len:
                # 在 chunk_size 范围内找最佳断点
                end = self._find_break_point(text, start, end)

            chunks.append(text[start:end].strip())
            start = end - self.chunk_overlap if end < text_len else text_len

        return chunks

    def _find_break_point(self, text: str, start: int, end: int) -> int:
        """从 end 往回搜索最近的自然断点。"""
        search_region = text[start:end]

        # 1) 双换行（段落边界）
        match = list(re.finditer(r"\n\s*\n", search_region))
        if match:
            return start + match[-1].start()

        # 2) 单换行
        match = list(re.finditer(r"\n", search_region))
        if match:
            return start + match[-1].start()

        # 3) 句号/问号/感叹号 + 空格（中英文句子边界）
        match = list(re.finditer(r"[。！？.!?]\s+", search_region))
        if match:
            return start + match[-1].end()

        # 4) 逗号/分号
        match = list(re.finditer(r"[，,;；]", search_region))
        if match:
            return start + match[-1].end()

        return end

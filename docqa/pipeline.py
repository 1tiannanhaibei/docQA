from .config import Config, get_config, set_config
from src.pdf_parser import PDFParser
from .text_splitter import TextSplitter
from .vector_store import VectorStore
from .conversation import Conversation


class DocQA:
    """长文档问答主流水线，组合 PDF 解析、文本分割、向量存储和对话管理。"""

    def __init__(self, config: Config | None = None):
        if config:
            set_config(config)
        self._cfg = get_config()

        self._splitter = TextSplitter()
        self._vector_store = VectorStore()
        self._conversation = Conversation()

    def load_pdf(self, filepath: str) -> int:
        """加载 PDF 文档并建立索引。

        Returns:
            索引的文本块数量
        """
        self._vector_store.clear()

        with PDFParser(filepath) as parser:
            pages = parser.parse_with_pages()

        chunks = self._splitter.split_with_metadata(pages)
        return self._vector_store.add_chunks(chunks)

    def ask(self, question: str) -> str:
        """基于已加载的文档回答用户问题。"""
        results = self._vector_store.search(question)
        return self._conversation.ask(question, context_chunks=results)

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        """仅检索相关文档片段，不进行问答。"""
        return self._vector_store.search(query, top_k=top_k)

    def reset(self):
        """重置对话历史和向量存储。"""
        self._conversation.reset()
        self._vector_store.clear()

    def reset_conversation(self):
        """仅重置对话历史。"""
        self._conversation.reset()

    @property
    def history(self) -> list[dict]:
        return self._conversation.history

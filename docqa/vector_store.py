import uuid
from .config import get_config


class VectorStore:
    """ChromaDB 向量存储封装，使用本地 sentence-transformers 模型做 embedding。"""

    def __init__(self):
        self._cfg = get_config()

        from sentence_transformers import SentenceTransformer
        self._embedder = SentenceTransformer(self._cfg.embedding_model)

        import chromadb
        self._chroma = chromadb.PersistentClient(path="./.docqa_chromadb")
        self._collection = self._chroma.get_or_create_collection("documents")

    def add_chunks(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        metadatas = [{"page": c.get("page", 0)} for c in chunks]
        ids = [str(uuid.uuid4()) for _ in chunks]

        embeddings = self._embed(texts)

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return len(chunks)

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        top_k = top_k or self._cfg.top_k
        query_embedding = self._embed([query])[0]

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        items = []
        ids_list = results.get("ids", [[]])[0]
        docs_list = results.get("documents", [[]])[0]
        metas_list = results.get("metadatas", [[]])[0]
        dists_list = results.get("distances", [[]])[0]

        for i, doc_id in enumerate(ids_list):
            items.append({
                "id": doc_id,
                "text": docs_list[i] if i < len(docs_list) else "",
                "page": metas_list[i].get("page", 0) if i < len(metas_list) else 0,
                "score": round(1 - dists_list[i], 4) if i < len(dists_list) else 0,
            })
        return items

    def clear(self):
        self._chroma.delete_collection("documents")
        self._collection = self._chroma.get_or_create_collection("documents")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.encode(texts, normalize_embeddings=True).tolist()

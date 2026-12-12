"""Shared agent memory: a FAISS vector store of solved problems (RAG).

The store starts with solved MBPP train/validation examples (disjoint from
every evaluation task). While the system runs, each task the agents solve
(judged only by *visible* tests, never the hidden ones) is written back, so
later agents can retrieve the team's own experience.
"""
from __future__ import annotations

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SharedMemory:
    def __init__(self, docs: list[dict] | None = None, model_name: str = EMBED_MODEL,
                 encoder=None):
        import faiss
        from sentence_transformers import SentenceTransformer
        self._enc = encoder or SentenceTransformer(model_name, device="cpu")
        self._index = faiss.IndexFlatIP(self._enc.get_sentence_embedding_dimension())
        self.docs: list[dict] = []
        if docs:
            self.add(docs)

    def fork(self) -> "SharedMemory":
        """An independent memory with the same contents (shares the encoder)."""
        return SharedMemory([{k: v for k, v in d.items() if k != "score"} for d in self.docs],
                            encoder=self._enc)

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self._enc.encode(texts, normalize_embeddings=True,
                                convert_to_numpy=True).astype("float32")

    def add(self, docs: list[dict]) -> None:
        self._index.add(self._embed([d["problem"] for d in docs]))
        self.docs.extend(docs)

    def search(self, query: str, k: int = 2, min_score: float = 0.3) -> list[dict]:
        if not self.docs:
            return []
        scores, ids = self._index.search(self._embed([query]), k)
        return [dict(self.docs[i], score=float(s))
                for s, i in zip(scores[0], ids[0]) if i >= 0 and s >= min_score]

    def __len__(self) -> int:
        return len(self.docs)


def format_examples(hits: list[dict]) -> str:
    if not hits:
        return ""
    parts = ["Related solved problems from the team memory (for reference only):"]
    for h in hits:
        parts.append(f"# Problem: {h['problem']}\n```python\n{h['solution']}\n```")
    return "\n\n".join(parts)

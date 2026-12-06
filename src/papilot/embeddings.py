"""CPU embeddings: all-MiniLM-L6-v2 through ONNX Runtime.

Same model the plan names, but run via the ONNX build that ships with
ChromaDB instead of sentence-transformers. That drops PyTorch (~1 GB install,
~500 MB RAM) from the stack, which matters when the whole budget for the LLM is
2 GB. The class implements LangChain's ``Embeddings`` interface, so any
LangChain vector store accepts it.

Why every vector has exactly 384 numbers: 384 is the hidden size of the
MiniLM-L6 architecture (6 transformer layers, ~22 M parameters), and a
passage's vector is the mean of its token vectors. It is a property of the
model, not a setting - a different dimension means a different model, a full
re-embed and a new evaluation run. MiniLM-L6 is the smallest widely used
sentence-embedding model and reaches hit@5 15/15 on this project's golden set,
so nothing measured so far justifies paying for 768 or 1024 dimensions.
"""

from __future__ import annotations

from functools import lru_cache

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from langchain_core.embeddings import Embeddings

from papilot.config import get_settings

EMBEDDING_DIMENSIONS = 384


class MiniLMEmbeddings(Embeddings):
    def __init__(self, batch_size: int = 32) -> None:
        # The ~80 MB model is downloaded to ~/.cache/chroma on first use.
        self._fn = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
        self._batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            out.extend(v.tolist() for v in self._fn(texts[i : i + self._batch_size]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._fn([text])[0].tolist()


@lru_cache
def get_embeddings() -> MiniLMEmbeddings:
    return MiniLMEmbeddings(batch_size=get_settings().embed_batch_size)

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from pdf_processor import Chunk

MODEL_NAME = "all-MiniLM-L6-v2"

_model: SentenceTransformer | None = None
_chunks: list[Chunk] = []
_index: faiss.IndexFlatIP | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _encode(texts: list[str]) -> np.ndarray:
    embeddings = _get_model().encode(texts, normalize_embeddings=True)
    return np.asarray(embeddings, dtype=np.float32)


def store_chunks(chunks: list[Chunk]) -> None:
    global _chunks, _index

    if not chunks:
        _chunks = []
        _index = None
        return

    embeddings = _encode([chunk["text"] for chunk in chunks])
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    _chunks = list(chunks)
    _index = index


def search_similar(question: str, top_k: int = 3) -> list[Chunk]:
    if _index is None or not _chunks:
        return []

    query_embedding = _encode([question])
    k = min(top_k, len(_chunks))
    _, indices = _index.search(query_embedding, k)

    results: list[Chunk] = []
    for idx in indices[0]:
        if idx < 0:
            continue
        results.append(_chunks[idx])

    return results


def clear_store() -> None:
    global _chunks, _index
    _chunks = []
    _index = None

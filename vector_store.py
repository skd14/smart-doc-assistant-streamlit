import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from sentence_transformers import SentenceTransformer

from pdf_processor import Chunk

COLLECTION_NAME = "document_chunks"
CHROMA_PATH = "./chroma_db"
MODEL_NAME = "all-MiniLM-L6-v2"

_client = None
_model = None


def _get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=CHROMA_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _get_collection():
    return _get_client().get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def store_chunks(chunks: list[Chunk]) -> None:
    if not chunks:
        return

    collection = _get_collection()
    texts = [chunk["text"] for chunk in chunks]
    embeddings = _get_model().encode(texts).tolist()

    ids = [f"chunk_{chunk['chunk_index']}" for chunk in chunks]
    metadatas = [
        {
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"],
        }
        for chunk in chunks
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )


def search_similar(question: str, top_k: int = 3) -> list[Chunk]:
    collection = _get_collection()

    if collection.count() == 0:
        return []

    query_embedding = _get_model().encode([question]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas"],
    )

    chunks: list[Chunk] = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    for document, metadata in zip(documents, metadatas):
        chunks.append(
            {
                "text": document,
                "page_number": int(metadata["page_number"]),
                "chunk_index": int(metadata["chunk_index"]),
            }
        )

    return chunks


def clear_store() -> None:
    try:
        _get_client().delete_collection(COLLECTION_NAME)
    except NotFoundError:
        pass

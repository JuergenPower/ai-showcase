import json
from typing import Any, Dict, List, Optional
from typing import TypedDict, List

from .config import STORAGE_PATH, UPLOADS_DIR


class ChunkType(TypedDict):
    chunk_id: int
    text: str
    embedding: List[float]

class DocumentType(TypedDict):
    document_id: str
    filename: str
    chunks: List[ChunkType]

StoreType = Dict[str, List[DocumentType]]


def ensure_store_exists() -> None:
    """Create uploads folder and empty store.json if not present."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    STORAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not STORAGE_PATH.exists():
        STORAGE_PATH.write_text(json.dumps({"documents": []}, indent=2), encoding="utf-8")


def load_store() -> StoreType:
    """Load the JSON store from disk."""
    ensure_store_exists()
    with STORAGE_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_store(store: StoreType) -> None:
    """Save the JSON store to disk."""
    with STORAGE_PATH.open("w", encoding="utf-8") as handle:
        json.dump(store, handle, indent=2, ensure_ascii=False)


def add_document(document: DocumentType) -> None:
    """Add a new document to the store."""
    store = load_store()
    store["documents"].append(document)
    save_store(store)


def get_document(document_id: str) -> Optional[DocumentType]:
    """Retrieve a document by ID."""
    store = load_store()
    for document in store["documents"]:
        if document["document_id"] == document_id:
            return document
    return None


def list_documents() -> List[DocumentType]:
    """Get all documents from the store."""
    store = load_store()
    return store.get("documents", [])


def search_chunks(
    query_embedding: List[float],
    top_k: int = 3,
    document_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Find the top-k chunks most similar to the query embedding."""
    from .rag import cosine_similarity

    store = load_store()
    candidates: List[Dict[str, Any]] = []

    for document in store.get("documents", []):
        if document_id and document["document_id"] != document_id:
            continue
        for chunk in document.get("chunks", []):
            embedding = chunk.get("embedding")
            if not embedding:
                continue
            score = cosine_similarity(query_embedding, embedding)
            candidates.append(
                {
                    "document_id": document["document_id"],
                    "filename": document["filename"],
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "score": score,
                }
            )

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:top_k]

import json
import math
import urllib.request
from typing import List, Optional, Tuple, TypedDict

from pypdf import PdfReader


class Chunk(TypedDict):
    id: int
    text: str
    embedding: Optional[List[float]]


class Message(TypedDict):
    role: str
    content: str


def read_pdf_text(pdf_path: str) -> str:
    """Read all text from a PDF file."""
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()


def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50) -> List[Chunk]:
    """Split text into overlapping chunks by word count."""
    words = text.split()
    if not words:
        return []

    chunks: List[Chunk] = []
    start = 0
    chunk_id = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words).strip()
        chunks.append({"id": chunk_id, "text": chunk_text, "embedding": None})

        chunk_id += 1
        start += chunk_size - overlap

    return chunks


def get_embedding(text: str, model: str = "llama3") -> List[float]:
    """Request an embedding vector from the local Ollama embeddings endpoint."""
    data: dict = {
        "model": model,
        "prompt": text,
    }

    req = urllib.request.Request(
        "http://localhost:11434/api/embeddings",
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(req) as response:
        result = json.loads(response.read().decode("utf-8"))

    if "embedding" in result:
        return result["embedding"]

    if "data" in result and isinstance(result["data"], list) and result["data"]:
        item = result["data"][0]
        if isinstance(item, dict) and "embedding" in item:
            return item["embedding"]

    raise ValueError("Unexpected embedding response format")


def embed_chunks(chunks: List[Chunk], model: str = "llama3") -> List[Chunk]:
    """Generate embeddings for every chunk."""
    embedded_chunks: List[Chunk] = []
    chunk_number: int = 1
    for chunk in chunks:
        print(f"Embedding chunk {chunk_number}/{len(chunks)} (ID: {chunk['id']})...")
        embedding = get_embedding(chunk["text"], model=model)
        embedded_chunks.append({"id": chunk["id"], "text": chunk["text"], "embedding": embedding})
        chunk_number += 1
    return embedded_chunks


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if len(a) != len(b):
        raise ValueError("Vectors must have the same length")
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def find_similar_chunks(
    query_embedding: List[float],
    chunks: List[Chunk],
    top_k: int = 3,
) -> List[Chunk]:
    """Return the top-k most similar chunks for a query embedding."""
    scored: List[Tuple[float, Chunk]] = []
    for chunk in chunks:
        if chunk["embedding"] is None:
            continue
        score = cosine_similarity(query_embedding, chunk["embedding"])
        scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]


def ask_llm_chat(messages: List[Message], model: str = "llama3") -> str:
    """Call the local Ollama /api/chat endpoint and return the assistant content."""
    data: dict = {
        "model": model,
        "messages": messages,
        "stream": False,
    }

    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(req) as response:
        result = json.loads(response.read().decode("utf-8"))

    if "message" in result and isinstance(result["message"], dict):
        return result["message"].get("content", "")

    if "response" in result:
        return result["response"]

    raise ValueError("Unexpected chat response format")


def build_rag_prompt(question: str, chunks: List[Chunk]) -> List[Message]:
    """Create a chat-history prompt using retrieved chunks and the user question."""
    context_text = "\n\n".join(f"Chunk {chunk['id']}: {chunk['text']}" for chunk in chunks)
    return [
        {"role": "user", "content": f"Use the following document excerpts to answer the question:\n\n{context_text}\n\nQuestion: {question}"}
    ]

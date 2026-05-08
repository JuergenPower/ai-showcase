from typing import List, Optional

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    message: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    document_id: Optional[str] = None
    top_k: int = Field(3, ge=1, le=10)
    model: str = Field("llama3", min_length=1)


class SourceChunk(BaseModel):
    document_id: str
    filename: str
    chunk_id: int
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    source_chunks: List[SourceChunk]


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    chunk_count: int

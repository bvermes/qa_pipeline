from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DocumentRecord(BaseModel):
    doc_id: str
    title: str
    group: str
    source: str
    source_url: str
    fetched_at: str
    text: str


class ChunkRecord(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    group: str
    source_url: str
    text: str
    word_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResult(BaseModel):
    chunk_id: str
    title: str
    group: str
    source_url: str
    text: str
    retrieval_score: float
    rerank_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[str] = Field(default_factory=list)
    context: list[SearchResult] = Field(default_factory=list)


class EvalExample(BaseModel):
    question: str
    reference_answer: str
    expected_sources: list[str]

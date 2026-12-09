"""Pydantic schemas for FastAPI request validation and response serialization."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

SearchMode = Literal["bm25", "vector", "hybrid", "reranked"]


class HealthResponse(BaseModel):
    """Health and index status returned by GET /health."""

    status: str
    collection: str
    indexed_papers: int
    embedding_model: str


class SearchRequest(BaseModel):
    """Input payload for POST /search."""

    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: SearchMode = Field(default="hybrid")
    category: str | None = Field(default=None)
    year_from: int | None = Field(default=None, ge=1990, le=2100)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be blank")
        return cleaned

    @field_validator("category")
    @classmethod
    def clean_category(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class PaperResult(BaseModel):
    """Single research paper returned by search."""

    id: str
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    date: str
    url: str
    score: float


class SearchResponse(BaseModel):
    """Response payload for POST /search."""

    query: str
    mode: SearchMode
    total_results: int
    latency_ms: float
    results: list[PaperResult]


class AskRequest(BaseModel):
    """Input payload for POST /ask."""

    question: str = Field(..., min_length=1, max_length=500)
    category: str | None = Field(default=None)
    year_from: int | None = Field(default=None, ge=1990, le=2100)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned

    @field_validator("category")
    @classmethod
    def clean_ask_category(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class AskResponse(BaseModel):
    """Response payload for POST /ask."""

    question: str
    answer: str
    latency_ms: float
    sources: list[PaperResult]

"""Application configuration loaded from environment variables (.env)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for paths, Qdrant, models, and external APIs."""

    app_name: str = "Research Paper Semantic Search"
    api_base_url: str = "http://127.0.0.1:8000"

    # Data paths
    data_dir: Path = Path("data")
    papers_file: Path = Path("data/papers.jsonl")

    # arXiv dataset defaults
    arxiv_category: str = "cs.CL"
    arxiv_api_url: str = "https://export.arxiv.org/api/query"

    # Qdrant configuration (local disk mode by default; URL overrides for server mode)
    qdrant_path: str = "./qdrant_data"
    qdrant_url: str = ""
    qdrant_collection: str = "arxiv_cs_cl"
    qdrant_pdf_collection: str = "arxiv_cs_cl_pdfs"

    # Embedding & reranker models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Stage 8 RAG LLM settings (loaded from .env; never hardcoded)
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-flash-latest"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()

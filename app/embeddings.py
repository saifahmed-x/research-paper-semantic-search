"""Sentence Transformers wrapper for paper and query embeddings."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import settings


@lru_cache
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the SentenceTransformer model once per process.

    Checks the local Hugging Face cache first for fast offline startup,
    and falls back to downloading if the model is not cached yet.
    """
    try:
        return SentenceTransformer(settings.embedding_model, local_files_only=True)
    except OSError:
        return SentenceTransformer(settings.embedding_model)


def get_embedding_dimension() -> int:
    """Return the vector size produced by the configured embedding model."""
    model = get_embedding_model()
    if hasattr(model, "get_embedding_dimension"):
        dim = model.get_embedding_dimension()
    else:
        dim = model.get_sentence_embedding_dimension()
    if dim is None:
        raise ValueError(f"Could not determine embedding dimension for {settings.embedding_model}")
    return int(dim)


def format_paper_text(title: str, abstract: str) -> str:
    """Combine paper title and abstract into a single string for embedding."""
    clean_title = title.strip()
    clean_abstract = abstract.strip()
    if clean_title and clean_abstract:
        return f"{clean_title}\n\n{clean_abstract}"
    return clean_title or clean_abstract


def embed_texts(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    """Convert a list of texts into normalized dense embedding vectors."""
    if not texts:
        return []
    vectors = get_embedding_model().encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    """Convert a single search query string into a normalized embedding vector."""
    return embed_texts([query], batch_size=1)[0]

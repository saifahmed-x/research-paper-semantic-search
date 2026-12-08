"""Cross-encoder reranking over candidate papers."""

from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.config import settings
from app.embeddings import format_paper_text


@lru_cache
def get_reranker_model() -> CrossEncoder:
    """Load and cache the CrossEncoder model once per process.

    Checks the local Hugging Face cache first for fast offline startup,
    and falls back to downloading if the model is not cached yet.
    """
    try:
        return CrossEncoder(settings.reranker_model, local_files_only=True)
    except OSError:
        return CrossEncoder(settings.reranker_model)


def rerank_papers(
    query: str,
    candidates: list[dict],
    top_k: int,
) -> list[dict]:
    """Score (query, paper) pairs with a cross-encoder and return the top_k results."""
    if not candidates or top_k <= 0:
        return []

    pairs = [
        (query, format_paper_text(paper.get("title", ""), paper.get("abstract", "")))
        for paper in candidates
    ]
    scores = get_reranker_model().predict(
        pairs,
        batch_size=16,
        show_progress_bar=False,
    )

    reranked: list[dict] = []
    for paper, score in zip(candidates, scores):
        updated = dict(paper)
        updated["score"] = float(score)
        reranked.append(updated)

    reranked.sort(key=lambda p: p["score"], reverse=True)
    return reranked[:top_k]

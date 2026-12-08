"""FastAPI backend for semantic search over indexed arXiv papers."""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.config import settings
from app.embeddings import embed_query, get_embedding_model
from app.schemas import HealthResponse, PaperResult, SearchRequest, SearchResponse
from app.vector_store import get_collection_count, get_qdrant_client, search_papers


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Open Qdrant once on startup, warm up the embedding model, and close cleanly on exit."""
    client = get_qdrant_client()
    app.state.qdrant_client = client
    get_embedding_model()
    try:
        yield
    finally:
        client.close()


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Return service health and number of indexed papers in Qdrant."""
    client = request.app.state.qdrant_client
    indexed_papers = get_collection_count(client, settings.qdrant_collection)
    return HealthResponse(
        status="ok",
        collection=settings.qdrant_collection,
        indexed_papers=indexed_papers,
        embedding_model=settings.embedding_model,
    )


@app.post("/search", response_model=SearchResponse)
def semantic_search(payload: SearchRequest, request: Request) -> SearchResponse:
    """Embed the user's query and return top-k semantically similar papers."""
    client = request.app.state.qdrant_client
    if get_collection_count(client, settings.qdrant_collection) == 0:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Collection '{settings.qdrant_collection}' is empty or missing. "
                "Stop FastAPI and run `python scripts/index_papers.py` first."
            ),
        )

    start_time = time.perf_counter()
    query_vector = embed_query(payload.query)
    hits = search_papers(
        client=client,
        collection_name=settings.qdrant_collection,
        query_vector=query_vector,
        limit=payload.top_k,
        category=payload.category,
        year_from=payload.year_from,
    )
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return SearchResponse(
        query=payload.query,
        total_results=len(hits),
        latency_ms=latency_ms,
        results=[PaperResult(**hit) for hit in hits],
    )

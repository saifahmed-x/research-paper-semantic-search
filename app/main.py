"""FastAPI backend for BM25, vector, hybrid (RRF), and cross-encoder reranked search."""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.bm25 import BM25Index, reciprocal_rank_fusion
from app.config import settings
from app.embeddings import embed_query, get_embedding_model
from app.rag import RAGError, answer_question
from app.reranker import get_reranker_model, rerank_papers
from app.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    PaperResult,
    SearchRequest,
    SearchResponse,
)
from app.vector_store import get_collection_count, get_qdrant_client, search_papers

HYBRID_CANDIDATE_POOL = 50
RERANK_CANDIDATE_POOL = 30
RRF_K = 60


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize Qdrant, embedding/reranker models, and BM25 index once on startup."""
    client = get_qdrant_client()
    app.state.qdrant_client = client
    get_embedding_model()
    get_reranker_model()
    app.state.bm25_index = (
        BM25Index.from_jsonl(settings.papers_file)
        if settings.papers_file.exists()
        else None
    )
    try:
        yield
    finally:
        client.close()


app = FastAPI(
    title=settings.app_name,
    version="0.3.0",
    lifespan=lifespan,
)


def _run_hybrid_search(
    client,
    bm25_index: BM25Index,
    query: str,
    limit: int,
    category: str | None,
    year_from: int | None,
) -> list[dict]:
    """Fetch top 50 BM25 and top 50 vector candidates and merge via RRF."""
    bm25_candidates = bm25_index.search(
        query=query,
        limit=HYBRID_CANDIDATE_POOL,
        category=category,
        year_from=year_from,
    )
    query_vector = embed_query(query)
    vector_candidates = search_papers(
        client=client,
        collection_name=settings.qdrant_collection,
        query_vector=query_vector,
        limit=HYBRID_CANDIDATE_POOL,
        category=category,
        year_from=year_from,
    )
    return reciprocal_rank_fusion(
        bm25_candidates,
        vector_candidates,
        k=RRF_K,
        limit=limit,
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
def search(payload: SearchRequest, request: Request) -> SearchResponse:
    """Search papers using bm25, vector, hybrid (RRF), or reranked retrieval."""
    client = request.app.state.qdrant_client
    bm25_index: BM25Index | None = request.app.state.bm25_index

    if payload.mode in ("vector", "hybrid", "reranked"):
        if get_collection_count(client, settings.qdrant_collection) == 0:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Collection '{settings.qdrant_collection}' is empty or missing. "
                    "Stop FastAPI and run `python scripts/index_papers.py` first."
                ),
            )

    if payload.mode in ("bm25", "hybrid", "reranked") and bm25_index is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Dataset file '{settings.papers_file}' is missing. "
                "Run `python scripts/fetch_papers.py` first."
            ),
        )

    start_time = time.perf_counter()

    if payload.mode == "bm25":
        assert bm25_index is not None
        hits = bm25_index.search(
            query=payload.query,
            limit=payload.top_k,
            category=payload.category,
            year_from=payload.year_from,
        )
    elif payload.mode == "vector":
        query_vector = embed_query(payload.query)
        hits = search_papers(
            client=client,
            collection_name=settings.qdrant_collection,
            query_vector=query_vector,
            limit=payload.top_k,
            category=payload.category,
            year_from=payload.year_from,
        )
    elif payload.mode == "hybrid":
        assert bm25_index is not None
        hits = _run_hybrid_search(
            client=client,
            bm25_index=bm25_index,
            query=payload.query,
            limit=payload.top_k,
            category=payload.category,
            year_from=payload.year_from,
        )
    else:
        assert bm25_index is not None
        hybrid_candidates = _run_hybrid_search(
            client=client,
            bm25_index=bm25_index,
            query=payload.query,
            limit=RERANK_CANDIDATE_POOL,
            category=payload.category,
            year_from=payload.year_from,
        )
        hits = rerank_papers(
            query=payload.query,
            candidates=hybrid_candidates,
            top_k=payload.top_k,
        )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return SearchResponse(
        query=payload.query,
        mode=payload.mode,
        total_results=len(hits),
        latency_ms=latency_ms,
        results=[PaperResult(**hit) for hit in hits],
    )


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    """Retrieve top 5 hybrid papers and answer the question using Gemini."""
    client = request.app.state.qdrant_client
    bm25_index: BM25Index | None = request.app.state.bm25_index

    if get_collection_count(client, settings.qdrant_collection) == 0:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Collection '{settings.qdrant_collection}' is empty or missing. "
                "Stop FastAPI and run `python scripts/index_papers.py` first."
            ),
        )
    if bm25_index is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Dataset file '{settings.papers_file}' is missing. "
                "Run `python scripts/fetch_papers.py` first."
            ),
        )

    start_time = time.perf_counter()
    sources = _run_hybrid_search(
        client=client,
        bm25_index=bm25_index,
        query=payload.question,
        limit=5,
        category=payload.category,
        year_from=payload.year_from,
    )
    try:
        answer = answer_question(payload.question, sources)
    except RAGError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return AskResponse(
        question=payload.question,
        answer=answer,
        latency_ms=latency_ms,
        sources=[PaperResult(**src) for src in sources],
    )

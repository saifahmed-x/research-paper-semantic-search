"""Qdrant vector store helpers supporting local disk mode and server URL mode."""

import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    Range,
    VectorParams,
)

from app.config import settings


def get_qdrant_client() -> QdrantClient:
    """Return a QdrantClient in server mode (if QDRANT_URL is set) or local disk mode.

    Note: In local disk mode, Qdrant locks the storage folder so only one process
    may open it at a time. Always close the client when done in CLI scripts.
    """
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)

    qdrant_dir = Path(settings.qdrant_path)
    qdrant_dir.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(qdrant_dir))


def paper_id_to_point_id(arxiv_id: str) -> str:
    """Map an arXiv ID deterministically to a UUID so upserts never duplicate points."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"arxiv:{arxiv_id}"))


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
) -> None:
    """Create the Qdrant collection with cosine similarity if it does not exist."""
    if client.collection_exists(collection_name):
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )


def _extract_year(date_str: str) -> int | None:
    """Parse 4-digit year from a YYYY-MM-DD date string."""
    prefix = date_str[:4]
    return int(prefix) if len(prefix) == 4 and prefix.isdigit() else None


def upsert_papers(
    client: QdrantClient,
    collection_name: str,
    papers: list[dict],
    vectors: list[list[float]],
) -> int:
    """Upsert a batch of papers and their vectors into Qdrant."""
    if len(papers) != len(vectors):
        raise ValueError("papers and vectors must have the same length")
    if not papers:
        return 0

    points: list[PointStruct] = []
    for paper, vector in zip(papers, vectors):
        payload = {
            "id": paper["id"],
            "title": paper["title"],
            "abstract": paper["abstract"],
            "authors": paper.get("authors", []),
            "categories": paper.get("categories", []),
            "date": paper.get("date", ""),
            "year": _extract_year(paper.get("date", "")),
            "url": paper.get("url", ""),
        }
        points.append(
            PointStruct(
                id=paper_id_to_point_id(paper["id"]),
                vector=vector,
                payload=payload,
            )
        )

    client.upsert(collection_name=collection_name, points=points, wait=True)
    return len(points)


def get_collection_count(client: QdrantClient, collection_name: str) -> int:
    """Return the number of points stored in a collection (0 if missing)."""
    if not client.collection_exists(collection_name):
        return 0
    return int(client.count(collection_name=collection_name, exact=True).count)


def search_papers(
    client: QdrantClient,
    collection_name: str,
    query_vector: list[float],
    limit: int = 5,
    category: str | None = None,
    year_from: int | None = None,
) -> list[dict]:
    """Search Qdrant for the closest papers by cosine similarity."""
    conditions = []
    if category:
        conditions.append(
            FieldCondition(key="categories", match=MatchValue(value=category))
        )
    if year_from is not None:
        conditions.append(
            FieldCondition(key="year", range=Range(gte=year_from))
        )

    query_filter = Filter(must=conditions) if conditions else None
    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )

    results: list[dict] = []
    for hit in response.points:
        payload = hit.payload or {}
        results.append(
            {
                "id": payload.get("id", ""),
                "title": payload.get("title", ""),
                "abstract": payload.get("abstract", ""),
                "authors": payload.get("authors", []),
                "categories": payload.get("categories", []),
                "date": payload.get("date", ""),
                "url": payload.get("url", ""),
                "score": float(hit.score),
            }
        )
    return results

"""Embed papers with all-MiniLM-L6-v2 and index them into local Qdrant (with terminal search test)."""

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

# Allow running directly as `python scripts/index_papers.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.embeddings import (
    embed_query,
    embed_texts,
    format_paper_text,
    get_embedding_dimension,
)
from app.vector_store import (
    ensure_collection,
    get_collection_count,
    get_qdrant_client,
    search_papers,
    upsert_papers,
)


def load_papers(papers_path: Path) -> list[dict]:
    """Load unique papers from JSONL, deduplicating by arXiv ID."""
    if not papers_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {papers_path}. Run scripts/fetch_papers.py first."
        )

    papers: list[dict] = []
    seen_ids: set[str] = set()

    with papers_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            paper = json.loads(line)
            paper_id = paper.get("id")
            if not paper_id or paper_id in seen_ids:
                continue
            seen_ids.add(paper_id)
            papers.append(paper)

    return papers


def index_all_papers(papers_path: Path, batch_size: int) -> None:
    """Embed title + abstract in batches and upsert into Qdrant idempotently."""
    papers = load_papers(papers_path)
    if not papers:
        print(f"[warn] No papers found in {papers_path}.")
        return

    print(f"[info] Loaded {len(papers)} unique papers from {papers_path}")
    print(f"[info] Loading embedding model: {settings.embedding_model}")
    vector_size = get_embedding_dimension()

    client = get_qdrant_client()
    try:
        ensure_collection(client, settings.qdrant_collection, vector_size)
        before_count = get_collection_count(client, settings.qdrant_collection)
        print(
            f"[info] Collection '{settings.qdrant_collection}' currently has "
            f"{before_count} points."
        )

        total_batches = (len(papers) + batch_size - 1) // batch_size
        with tqdm(total=len(papers), desc="Indexing papers", unit="paper") as pbar:
            for batch_idx, start in enumerate(range(0, len(papers), batch_size), start=1):
                batch = papers[start : start + batch_size]
                texts = [
                    format_paper_text(p.get("title", ""), p.get("abstract", ""))
                    for p in batch
                ]
                vectors = embed_texts(texts, batch_size=batch_size)
                upsert_papers(client, settings.qdrant_collection, batch, vectors)
                pbar.update(len(batch))
                pbar.set_postfix(batch=f"{batch_idx}/{total_batches}")

        after_count = get_collection_count(client, settings.qdrant_collection)
        print(
            f"[done] Indexing complete. Collection '{settings.qdrant_collection}' "
            f"now has {after_count} points (before: {before_count})."
        )
    finally:
        client.close()


def run_terminal_search(query: str, top_k: int) -> None:
    """Embed a terminal query and print the top-k matching papers from Qdrant."""
    client = get_qdrant_client()
    try:
        total_points = get_collection_count(client, settings.qdrant_collection)
        if total_points == 0:
            print(
                f"[warn] Collection '{settings.qdrant_collection}' is empty or missing. "
                "Run `python scripts/index_papers.py` first."
            )
            return

        query_vector = embed_query(query)
        results = search_papers(
            client=client,
            collection_name=settings.qdrant_collection,
            query_vector=query_vector,
            limit=top_k,
        )

        print(f"\nQuery: {query!r} (searching {total_points} indexed papers)\n")
        for rank, hit in enumerate(results, start=1):
            cats = ", ".join(hit["categories"])
            print(f"{rank}. [{hit['score']:.4f}] {hit['title']}")
            print(f"   ID: {hit['id']} | Date: {hit['date']} | Categories: {cats}")
            print(f"   URL: {hit['url']}\n")
    finally:
        client.close()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Index fetched papers into Qdrant or run a test semantic search."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=settings.papers_file,
        help=f"Input JSONL path (default: {settings.papers_file}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for embedding and Qdrant upserts (default: 64).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="If provided, skip indexing and run a semantic search test query.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to display for --query (default: 5).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.query:
        run_terminal_search(query=args.query, top_k=args.top_k)
        return

    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be a positive integer.")

    index_all_papers(papers_path=args.input, batch_size=args.batch_size)


if __name__ == "__main__":
    main()

"""Pool top-5 candidates from all 4 search methods into eval/labels.csv for manual labeling."""

import csv
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.bm25 import BM25Index, reciprocal_rank_fusion
from app.config import settings
from app.embeddings import embed_query, get_embedding_model
from app.reranker import get_reranker_model, rerank_papers
from app.vector_store import get_collection_count, get_qdrant_client, search_papers

QUERIES_PATH = Path("eval/queries.json")
LABELS_PATH = Path("eval/labels.csv")
TOP_K = 5
HYBRID_CANDIDATE_POOL = 50
RERANK_CANDIDATE_POOL = 30
RRF_K = 60


def load_queries(path: Path) -> list[str]:
    """Load query strings from eval/queries.json."""
    items = json.loads(path.read_text(encoding="utf-8"))
    return [item["query"] if isinstance(item, dict) else str(item) for item in items]


def load_existing_labels(path: Path) -> tuple[dict[tuple[str, str], dict], list[dict]]:
    """Load existing eval/labels.csv rows so existing labels are never overwritten."""
    if not path.exists():
        return {}, []

    by_key: dict[tuple[str, str], dict] = {}
    ordered: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["query"], row["id"])
            if key not in by_key:
                by_key[key] = row
                ordered.append(row)
    return by_key, ordered


def main() -> None:
    queries = load_queries(QUERIES_PATH)
    existing_by_key, existing_rows = load_existing_labels(LABELS_PATH)

    bm25_index = BM25Index.from_jsonl(settings.papers_file)
    get_embedding_model()
    get_reranker_model()
    client = get_qdrant_client()

    try:
        if get_collection_count(client, settings.qdrant_collection) == 0:
            raise SystemExit(
                f"Qdrant collection '{settings.qdrant_collection}' is empty. "
                "Run `python scripts/index_papers.py` first."
            )

        new_rows: list[dict] = []
        seen_keys = set(existing_by_key.keys())

        for query in queries:
            bm25_50 = bm25_index.search(query, limit=HYBRID_CANDIDATE_POOL)
            q_vec = embed_query(query)
            vec_50 = search_papers(
                client, settings.qdrant_collection, q_vec, limit=HYBRID_CANDIDATE_POOL
            )
            hybrid_30 = reciprocal_rank_fusion(
                bm25_50, vec_50, k=RRF_K, limit=RERANK_CANDIDATE_POOL
            )
            reranked_5 = rerank_papers(query, hybrid_30, top_k=TOP_K)

            pooled = bm25_50[:TOP_K] + vec_50[:TOP_K] + hybrid_30[:TOP_K] + reranked_5
            query_rows: list[dict] = []
            for paper in pooled:
                key = (query, paper["id"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                query_rows.append(
                    {
                        "query": query,
                        "id": paper["id"],
                        "title": paper["title"],
                        "abstract": paper["abstract"],
                        "label": "",
                    }
                )

            random.shuffle(query_rows)
            new_rows.extend(query_rows)

        all_rows = existing_rows + new_rows
        LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LABELS_PATH.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["query", "id", "title", "abstract", "label"]
            )
            writer.writeheader()
            writer.writerows(all_rows)

        print(
            f"[done] Kept {len(existing_rows)} existing rows, "
            f"added {len(new_rows)} new rows -> {LABELS_PATH} (total {len(all_rows)})."
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()

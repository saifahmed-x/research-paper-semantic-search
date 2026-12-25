"""Evaluate bm25, vector, hybrid, and reranked search against eval/labels.csv."""

import csv
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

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
RESULTS_PATH = Path("eval/results.md")
PER_QUERY_PATH = Path("eval/per_query.json")
TOP_K = 5
HYBRID_CANDIDATE_POOL = 50
RERANK_CANDIDATE_POOL = 30
RRF_K = 60
METHODS = ("bm25", "vector", "hybrid", "reranked")


def load_queries(path: Path) -> list[str]:
    """Load query strings from eval/queries.json."""
    items = json.loads(path.read_text(encoding="utf-8"))
    return [item["query"] if isinstance(item, dict) else str(item) for item in items]


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    """Load relevance labels (0, 1, 2) from eval/labels.csv; fail if any is blank."""
    if not path.exists():
        raise SystemExit(f"Labels file not found: {path}. Run scripts/make_pool.py first.")

    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    invalid_rows: list[str] = []

    with path.open("r", encoding="utf-8", newline="") as f:
        for row_num, row in enumerate(csv.DictReader(f), start=2):
            raw_label = (row.get("label") or "").strip()
            if raw_label not in {"0", "1", "2"}:
                invalid_rows.append(
                    f"line {row_num} (id={row.get('id')}, label={raw_label!r})"
                )
                continue
            qrels[row["query"]][row["id"]] = int(raw_label)

    if invalid_rows:
        sample = "; ".join(invalid_rows[:5])
        raise SystemExit(
            f"Found {len(invalid_rows)} blank or invalid labels in {path}. "
            f"All labels must be 0, 1, or 2. Examples: {sample}"
        )
    return qrels


def recall_at_k(ranked_ids: list[str], rels: dict[str, int], k: int = 5) -> float | None:
    """Fraction of relevant docs (label 1 or 2) retrieved in top k."""
    relevant = {pid for pid, label in rels.items() if label >= 1}
    if not relevant:
        return None
    hits = sum(1 for pid in ranked_ids[:k] if pid in relevant)
    return hits / len(relevant)


def mrr_at_k(ranked_ids: list[str], rels: dict[str, int], k: int = 5) -> float | None:
    """Reciprocal rank of the first relevant doc (label 1 or 2) in top k."""
    relevant = {pid for pid, label in rels.items() if label >= 1}
    if not relevant:
        return None
    for rank, pid in enumerate(ranked_ids[:k], start=1):
        if pid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: list[str], rels: dict[str, int], k: int = 5) -> float | None:
    """Normalized Discounted Cumulative Gain at k using graded labels (0, 1, 2)."""
    ideal_rels = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    if not ideal_rels:
        return None

    def dcg(scores: list[int]) -> float:
        return sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(scores, start=1))

    idcg = dcg(ideal_rels)
    if idcg == 0.0:
        return None
    actual_rels = [rels.get(pid, 0) for pid in ranked_ids[:k]]
    return dcg(actual_rels) / idcg


def run_method(
    method: str,
    query: str,
    bm25_index: BM25Index,
    client,
) -> list[str]:
    """Execute one search method and return top-k paper IDs."""
    if method == "bm25":
        hits = bm25_index.search(query, limit=TOP_K)
    elif method == "vector":
        q_vec = embed_query(query)
        hits = search_papers(client, settings.qdrant_collection, q_vec, limit=TOP_K)
    elif method == "hybrid":
        bm25_50 = bm25_index.search(query, limit=HYBRID_CANDIDATE_POOL)
        q_vec = embed_query(query)
        vec_50 = search_papers(
            client, settings.qdrant_collection, q_vec, limit=HYBRID_CANDIDATE_POOL
        )
        hits = reciprocal_rank_fusion(bm25_50, vec_50, k=RRF_K, limit=TOP_K)
    else:
        bm25_50 = bm25_index.search(query, limit=HYBRID_CANDIDATE_POOL)
        q_vec = embed_query(query)
        vec_50 = search_papers(
            client, settings.qdrant_collection, q_vec, limit=HYBRID_CANDIDATE_POOL
        )
        hybrid_30 = reciprocal_rank_fusion(
            bm25_50, vec_50, k=RRF_K, limit=RERANK_CANDIDATE_POOL
        )
        hits = rerank_papers(query, hybrid_30, top_k=TOP_K)
    return [h["id"] for h in hits]


def main() -> None:
    queries = load_queries(QUERIES_PATH)
    qrels = load_qrels(LABELS_PATH)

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

        # Warmup pass so timings reflect warm latency
        for method in METHODS:
            run_method(method, queries[0], bm25_index, client)

        rows_md: list[str] = []
        per_query_rows: list[dict] = []
        for method in METHODS:
            recalls, mrrs, ndcgs, latencies = [], [], [], []
            for query in queries:
                t0 = time.perf_counter()
                ranked_ids = run_method(method, query, bm25_index, client)
                latency_ms = (time.perf_counter() - t0) * 1000
                latencies.append(latency_ms)

                rels = qrels.get(query, {})
                r = recall_at_k(ranked_ids, rels, TOP_K)
                m = mrr_at_k(ranked_ids, rels, TOP_K)
                n = ndcg_at_k(ranked_ids, rels, TOP_K)
                if r is not None:
                    recalls.append(r)
                if m is not None:
                    mrrs.append(m)
                if n is not None:
                    ndcgs.append(n)

                per_query_rows.append(
                    {
                        "method": method,
                        "query": query,
                        "recall": None if r is None else round(r, 4),
                        "mrr": None if m is None else round(m, 4),
                        "ndcg": None if n is None else round(n, 4),
                        "latency_ms": round(latency_ms, 2),
                        "top_ids": ranked_ids[:TOP_K],
                    }
                )

            med_ms = statistics.median(latencies)
            p95_ms = float(np.percentile(latencies, 95))
            avg_recall = statistics.mean(recalls) if recalls else 0.0
            avg_mrr = statistics.mean(mrrs) if mrrs else 0.0
            avg_ndcg = statistics.mean(ndcgs) if ndcgs else 0.0

            rows_md.append(
                f"| {method} | {avg_recall:.4f} | {avg_mrr:.4f} | {avg_ndcg:.4f} "
                f"| {med_ms:.2f} | {p95_ms:.2f} |"
            )

        report = "\n".join(
            [
                "# Search Evaluation Results",
                "",
                f"- Queries evaluated: {len(queries)}",
                f"- Queries with >= 1 relevant judgment: {len(recalls)}",
                f"- Relevance rule: labels `1` and `2` count as relevant; `nDCG@5` uses graded `0/1/2`",
                "",
                "| Method | Recall@5 | MRR@5 | nDCG@5 | Median Latency (ms) | p95 Latency (ms) |",
                "|---|---:|---:|---:|---:|---:|",
                *rows_md,
                "",
            ]
        )

        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(report, encoding="utf-8")
        PER_QUERY_PATH.write_text(
            json.dumps(per_query_rows, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(report)
        print(f"[done] Saved evaluation report to {RESULTS_PATH}")
        print(f"[done] Saved per-query results to {PER_QUERY_PATH}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
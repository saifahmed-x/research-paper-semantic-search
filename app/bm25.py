"""BM25 keyword search and Reciprocal Rank Fusion (RRF) over arXiv papers."""

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, split alphanumeric terms, and drop common stopwords."""
    raw_tokens = TOKEN_PATTERN.findall(text.lower())
    filtered = [tok for tok in raw_tokens if tok not in STOPWORDS]
    return filtered if filtered else raw_tokens


def _extract_year(date_str: str) -> int | None:
    """Parse 4-digit year from a YYYY-MM-DD date string."""
    prefix = date_str[:4]
    return int(prefix) if len(prefix) == 4 and prefix.isdigit() else None


class BM25Index:
    """In-memory BM25 index built from data/papers.jsonl."""

    def __init__(self, papers: list[dict]) -> None:
        self.papers = papers
        corpus_tokens = [
            tokenize(f"{p.get('title', '')}\n\n{p.get('abstract', '')}")
            for p in papers
        ]
        self._bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None

    @classmethod
    def from_jsonl(cls, papers_path: Path) -> "BM25Index":
        """Load deduplicated papers from a JSONL file and build the BM25 index."""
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
                papers.append(
                    {
                        "id": paper_id,
                        "title": paper.get("title", ""),
                        "abstract": paper.get("abstract", ""),
                        "authors": paper.get("authors", []),
                        "categories": paper.get("categories", []),
                        "date": paper.get("date", ""),
                        "year": _extract_year(paper.get("date", "")),
                        "url": paper.get("url", ""),
                    }
                )

        return cls(papers)

    def search(
        self,
        query: str,
        limit: int = 5,
        category: str | None = None,
        year_from: int | None = None,
    ) -> list[dict]:
        """Score papers with BM25, apply metadata filters, and return top-k matches."""
        if not self._bm25 or not self.papers:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(self.papers)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )

        results: list[dict] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break

            paper = self.papers[idx]
            if category and category not in paper["categories"]:
                continue
            if year_from is not None:
                paper_year = paper["year"]
                if paper_year is None or paper_year < year_from:
                    continue

            results.append(
                {
                    "id": paper["id"],
                    "title": paper["title"],
                    "abstract": paper["abstract"],
                    "authors": paper["authors"],
                    "categories": paper["categories"],
                    "date": paper["date"],
                    "url": paper["url"],
                    "score": score,
                }
            )
            if len(results) >= limit:
                break

        return results


def reciprocal_rank_fusion(
    *rankings: list[dict],
    k: int = 60,
    limit: int = 5,
) -> list[dict]:
    """Merge multiple ranked result lists using Reciprocal Rank Fusion (RRF)."""
    fused_scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    papers_by_id: dict[str, dict] = {}

    for ranking in rankings:
        for rank, paper in enumerate(ranking, start=1):
            paper_id = paper["id"]
            fused_scores[paper_id] = fused_scores.get(paper_id, 0.0) + 1.0 / (k + rank)
            if paper_id not in best_rank or rank < best_rank[paper_id]:
                best_rank[paper_id] = rank
            if paper_id not in papers_by_id:
                papers_by_id[paper_id] = paper

    sorted_ids = sorted(
        fused_scores.keys(),
        key=lambda pid: (-fused_scores[pid], best_rank[pid], pid),
    )

    merged: list[dict] = []
    for pid in sorted_ids[:limit]:
        paper = dict(papers_by_id[pid])
        paper["score"] = fused_scores[pid]
        merged.append(paper)

    return merged

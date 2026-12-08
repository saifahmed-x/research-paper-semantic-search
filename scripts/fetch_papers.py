"""Fetch cs.CL research papers from the arXiv API with rate limiting, 429 backoff, and resume support."""

import argparse
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

# Allow running directly as `python scripts/fetch_papers.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
MIN_REQUEST_INTERVAL_SECONDS = 5.0
RATE_LIMIT_BACKOFF_SECONDS = (60.0, 120.0, 300.0)
TRANSIENT_BACKOFF_SECONDS = (5.0, 15.0, 45.0)
MAX_CONSECUTIVE_EMPTY_PAGES = 3
USER_AGENT = (
    "ResearchPaperSemanticSearch/1.0 "
    "(academic student project; Python/requests; arXiv cs.CL dataset)"
)


def normalize_whitespace(text: str | None) -> str:
    """Collapse newlines and repeated whitespace into single spaces."""
    if not text:
        return ""
    return " ".join(text.split())


def extract_arxiv_id(raw_id_url: str) -> str:
    """Extract canonical arXiv ID without version suffix (e.g., 2412.01234)."""
    raw_id = raw_id_url.strip().split("/abs/")[-1]
    return re.sub(r"v\d+$", "", raw_id)


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse an HTTP Retry-After header (seconds or HTTP-date) into seconds."""
    if not header_value:
        return None

    value = header_value.strip()
    if not value:
        return None

    try:
        return max(0.0, float(value))
    except ValueError:
        pass

    try:
        retry_dt = parsedate_to_datetime(value)
        if retry_dt.tzinfo is None:
            retry_dt = retry_dt.replace(tzinfo=timezone.utc)
        delta = (retry_dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


def parse_feed(xml_text: str) -> list[dict]:
    """Parse an arXiv Atom XML response into a list of paper dictionaries."""
    if not xml_text or not xml_text.strip():
        return []

    root = ET.fromstring(xml_text)
    entries = root.findall("atom:entry", ATOM_NS)
    papers: list[dict] = []

    for entry in entries:
        raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
        paper_id = extract_arxiv_id(raw_id)
        if not paper_id:
            continue

        title = normalize_whitespace(entry.findtext("atom:title", default="", namespaces=ATOM_NS))
        abstract = normalize_whitespace(entry.findtext("atom:summary", default="", namespaces=ATOM_NS))

        # Skip error entries returned by arXiv API as pseudo-entries
        if title.lower() == "error":
            continue

        authors = [
            normalize_whitespace(author.findtext("atom:name", default="", namespaces=ATOM_NS))
            for author in entry.findall("atom:author", ATOM_NS)
        ]
        authors = [a for a in authors if a]

        categories: list[str] = []
        for cat in entry.findall("atom:category", ATOM_NS):
            term = (cat.attrib.get("term") or "").strip()
            if term and term not in categories:
                categories.append(term)

        published = entry.findtext("atom:published", default="", namespaces=ATOM_NS).strip()
        date_str = published[:10] if len(published) >= 10 else published

        papers.append(
            {
                "id": paper_id,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "categories": categories,
                "date": date_str,
                "url": f"https://arxiv.org/abs/{paper_id}",
            }
        )

    return papers


def load_existing_papers(output_path: Path) -> tuple[list[dict], set[str]]:
    """Load previously saved papers from JSONL so runs can resume without duplicates."""
    if not output_path.exists():
        return [], set()

    papers: list[dict] = []
    seen_ids: set[str] = set()

    with output_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                paper = json.loads(line)
            except json.JSONDecodeError:
                print(f"[warn] Skipping malformed line {line_num} in {output_path}")
                continue

            paper_id = paper.get("id")
            if not paper_id or paper_id in seen_ids:
                continue

            seen_ids.add(paper_id)
            papers.append(paper)

    return papers, seen_ids


def append_papers(output_path: Path, papers: list[dict]) -> None:
    """Append newly fetched papers to the JSONL file and flush to disk."""
    if not papers:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as f:
        for paper in papers:
            f.write(json.dumps(paper, ensure_ascii=False) + "\n")
        f.flush()


def fetch_batch_with_retries(
    session: requests.Session,
    start: int,
    max_results: int,
    min_interval: float,
    last_request_time: float | None,
) -> tuple[list[dict] | None, float]:
    """Fetch one page from arXiv.

    Returns:
        (papers, last_request_time) on success,
        ([], last_request_time) if arXiv returned an empty feed after retries, or
        (None, last_request_time) if retries ran out due to rate limiting or errors.
    """
    params = {
        "search_query": f"cat:{settings.arxiv_category}",
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "start": start,
        "max_results": max_results,
    }
    headers = {"User-Agent": USER_AGENT}

    rate_limit_attempt = 0
    transient_attempt = 0

    while True:
        if last_request_time is not None:
            elapsed = time.monotonic() - last_request_time
            wait_needed = max(0.0, min_interval - elapsed)
            if wait_needed > 0:
                time.sleep(wait_needed)

        last_request_time = time.monotonic()
        try:
            response = session.get(
                settings.arxiv_api_url,
                params=params,
                headers=headers,
                timeout=30,
            )

            if response.status_code == 429:
                if rate_limit_attempt >= len(RATE_LIMIT_BACKOFF_SECONDS):
                    print(f"[warn] HTTP 429 retries exhausted at start={start}.")
                    return None, last_request_time

                retry_after = parse_retry_after(response.headers.get("Retry-After"))
                if retry_after is not None:
                    wait_seconds = max(retry_after, min_interval)
                    reason = f"Retry-After header ({retry_after:.1f}s)"
                else:
                    wait_seconds = RATE_LIMIT_BACKOFF_SECONDS[rate_limit_attempt]
                    reason = "default 429 backoff"

                rate_limit_attempt += 1
                print(
                    f"[warn] HTTP 429 rate-limited at start={start}. "
                    f"Waiting {wait_seconds:.1f}s ({reason}; "
                    f"retry {rate_limit_attempt}/{len(RATE_LIMIT_BACKOFF_SECONDS)})..."
                )
                time.sleep(wait_seconds)
                continue

            if response.status_code in (500, 502, 503, 504):
                raise requests.HTTPError(
                    f"Transient HTTP {response.status_code} from arXiv",
                    response=response,
                )

            response.raise_for_status()
            batch = parse_feed(response.text)

            if not batch:
                if transient_attempt >= len(TRANSIENT_BACKOFF_SECONDS):
                    print(f"[warn] Empty response at start={start} after retries.")
                    return [], last_request_time

                wait_seconds = TRANSIENT_BACKOFF_SECONDS[transient_attempt]
                transient_attempt += 1
                print(
                    f"[warn] Empty response at start={start}. "
                    f"Retrying in {wait_seconds:.1f}s "
                    f"({transient_attempt}/{len(TRANSIENT_BACKOFF_SECONDS)})..."
                )
                time.sleep(wait_seconds)
                continue

            return batch, last_request_time

        except (requests.RequestException, ET.ParseError) as exc:
            if transient_attempt >= len(TRANSIENT_BACKOFF_SECONDS):
                print(f"[warn] Request retries exhausted at start={start}: {exc}")
                return None, last_request_time

            wait_seconds = TRANSIENT_BACKOFF_SECONDS[transient_attempt]
            transient_attempt += 1
            print(
                f"[warn] Request failed at start={start} ({exc}). "
                f"Retrying in {wait_seconds:.1f}s "
                f"({transient_attempt}/{len(TRANSIENT_BACKOFF_SECONDS)})..."
            )
            time.sleep(wait_seconds)


def fetch_papers(
    limit: int,
    output_path: Path,
    batch_size: int = 100,
    delay: float = MIN_REQUEST_INTERVAL_SECONDS,
) -> list[dict]:
    """Fetch up to `limit` deduplicated cs.CL papers, saving incrementally."""
    min_interval = max(delay, MIN_REQUEST_INTERVAL_SECONDS)
    collected, seen_ids = load_existing_papers(output_path)

    if collected:
        print(
            f"[info] Resuming from {output_path}: "
            f"loaded {len(collected)} unique saved papers."
        )

    if len(collected) >= limit:
        print(
            f"[done] Already have {len(collected)} unique papers in {output_path} "
            f"(target: {limit}). Nothing to fetch."
        )
        return collected

    start = len(collected)
    consecutive_empty = 0
    last_request_time: float | None = None

    with requests.Session() as session:
        while len(collected) < limit:
            remaining = limit - len(collected)
            current_batch_size = min(batch_size, remaining)

            batch, last_request_time = fetch_batch_with_retries(
                session=session,
                start=start,
                max_results=current_batch_size,
                min_interval=min_interval,
                last_request_time=last_request_time,
            )

            if batch is None:
                print(
                    f"[stop] Retries exhausted at start={start}. "
                    f"Kept {len(collected)} saved papers in {output_path}. "
                    "Re-run the script later to resume."
                )
                break

            if not batch:
                consecutive_empty += 1
                if consecutive_empty >= MAX_CONSECUTIVE_EMPTY_PAGES:
                    print(
                        f"[stop] Stopping early after {MAX_CONSECUTIVE_EMPTY_PAGES} "
                        f"consecutive empty responses. Kept {len(collected)} saved papers."
                    )
                    break
                start += current_batch_size
                continue

            consecutive_empty = 0
            new_papers: list[dict] = []
            for paper in batch:
                if paper["id"] in seen_ids:
                    continue
                seen_ids.add(paper["id"])
                collected.append(paper)
                new_papers.append(paper)
                if len(collected) >= limit:
                    break

            append_papers(output_path, new_papers)
            print(
                f"[info] start={start}: received {len(batch)}, "
                f"saved {len(new_papers)} new unique (total {len(collected)}/{limit})"
            )
            start += len(batch)

    print(f"[done] Total saved papers in {output_path}: {len(collected)}")
    return collected


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Fetch newest cs.CL papers from arXiv into a JSONL file."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=2000,
        help="Maximum number of unique papers to store (default: 2000).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of papers requested per arXiv API call (default: 100).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=MIN_REQUEST_INTERVAL_SECONDS,
        help="Minimum seconds between requests, clamped to >= 5.0 (default: 5.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.papers_file,
        help=f"Output JSONL file path (default: {settings.papers_file}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.limit <= 0:
        raise SystemExit("--limit must be a positive integer.")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be a positive integer.")

    fetch_papers(
        limit=args.limit,
        output_path=args.output,
        batch_size=args.batch_size,
        delay=args.delay,
    )


if __name__ == "__main__":
    main()

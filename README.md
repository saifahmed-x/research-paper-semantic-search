# ResearchSearch AI: Research Paper Semantic Search

Hybrid search (BM25 + embeddings) over 2,000 arXiv cs.CL papers, with an optional cross-encoder reranker, cited Q&A over abstracts, a FastAPI backend, a Streamlit dashboard and a small retrieval benchmark.

![Overview dashboard](docs/overview.png)

## Features
- Four search modes: **BM25**, **vector**, **hybrid** (Reciprocal Rank Fusion) and **reranked** (cross-encoder).
- Filters by arXiv category and minimum publication year.
- **Method Showdown:** run one query through all four methods side by side, with overlap highlighting and live latency.
- **Evaluation tab:** Recall@5, MRR@5, nDCG@5 and latency for each method, plus a per-query breakdown.
- **Q&A over indexed abstracts** with paper-level citations (Gemini). It answers only from the top 5 retrieved abstracts and refuses when the papers do not answer.
- FastAPI endpoints: `GET /health`, `POST /search`, `POST /ask`.

## Dashboard
| Method Showdown | Evaluation |
|---|---|
| ![Method Showdown](docs/showdown.png) | ![Evaluation](docs/evaluation.png) |

## Tech stack
Python 3.13, FastAPI, Streamlit, Plotly, Qdrant (local mode), Sentence Transformers (`all-MiniLM-L6-v2`, 384 dimensions), `rank-bm25`, cross-encoder (`ms-marco-MiniLM-L-6-v2`), Gemini API (Q&A only).

## How it works
1. `scripts/fetch_papers.py` downloads papers from the arXiv API with rate limiting, retries and resume.
2. `scripts/index_papers.py` embeds title + abstract and stores the vectors in Qdrant.
3. At query time, BM25 and vector search each return their top 50, fused with RRF (k=60).
4. Reranked mode scores the top 30 hybrid results with a cross-encoder.
5. Q&A sends the top 5 hybrid abstracts to Gemini and keeps only citations that point to a real source.

## Evaluation
20 queries and 213 labelled query-paper pairs (labels 0, 1, 2; labels 1 and 2 count as relevant). Reproduce with `python scripts/evaluate.py`.

| Method | Recall@5 | MRR@5 | nDCG@5 | Median latency |
|---|---|---|---|---|
| BM25 | 0.525 | 0.942 | 0.813 | 1.3 ms |
| Vector | 0.435 | 0.900 | 0.682 | 5.8 ms |
| Hybrid | 0.525 | 0.967 | 0.829 | 8.3 ms |
| Reranked | 0.518 | 0.975 | 0.824 | 224 ms |

Observations: hybrid had the highest nDCG@5 and was far above vector-only search. Reranking had the highest MRR@5 but was about 27 times slower than hybrid, so hybrid is the default. Exact values for the latest run are in `eval/results.md`.

**Limitations**
- Only 20 queries, so differences are observed values, not tested for statistical significance.
- Relevance labels are LLM-assisted and have not yet been manually verified; a manual spot-check is pending.
- Judgments are pooled: only papers returned by the methods were labelled.
- Latency is measured on a local machine with models already loaded.
- Q&A citations point to whole abstracts, not full-text passages, and each question is answered independently.
- No automated tests yet and no live deployment.

## Setup
```bash
git clone https://github.com/saifahmed-x/research-paper-semantic-search.git
cd research-paper-semantic-search
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The paper data and the search index are not stored in this repository. Build them once:
```bash
python scripts/fetch_papers.py   # downloads papers (can take a while because of arXiv rate limits)
python scripts/index_papers.py   # builds the Qdrant index
```

Optional, for the Q&A tab: copy `.env.example` to `.env` and set your own Gemini key.
```bash
cp .env.example .env
# edit .env: GEMINI_API_KEY=your_key_here
```
Never commit `.env`.

## Run
Start the backend, then the dashboard in a second terminal:
```bash
uvicorn app.main:app --port 8000
streamlit run frontend/streamlit_app.py
```
Open http://localhost:8501.

To re-run the benchmark, stop the FastAPI server first (Qdrant local mode allows one process), then run `python scripts/evaluate.py`.

## Project structure
```
app/         FastAPI backend: search, BM25, vector store, reranker, Q&A
frontend/    Streamlit dashboard
scripts/     data fetching, indexing, evaluation
eval/        queries, labels, results and per-query results
docs/        dashboard screenshots
```
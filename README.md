# Research Paper Semantic Search

Hybrid search (BM25 + embeddings) over 2,000 arXiv cs.CL papers, with an optional cross-encoder reranker, a FastAPI backend, a Streamlit UI and a small evaluation benchmark.

## Features
- 4 search modes: BM25, vector, hybrid (Reciprocal Rank Fusion) and reranked
- Filters by arXiv category and minimum year
- FastAPI endpoints: `GET /health`, `POST /search`
- Streamlit UI to compare the modes
- Reproducible evaluation (Recall@5, MRR@5, nDCG@5, latency)

## Tech stack
Python, FastAPI, Qdrant (local mode), Sentence Transformers (`all-MiniLM-L6-v2`), `rank-bm25`, cross-encoder (`ms-marco-MiniLM-L-6-v2`), Streamlit.

## How it works
1. `fetch_papers.py` downloads papers from the arXiv API with rate limiting, retries and resume.
2. `index_papers.py` embeds title + abstract and stores vectors in Qdrant.
3. At query time: BM25 and vector search each return the top 50, fused with RRF (k=60).
4. Reranked mode scores the top 30 hybrid results with a cross-encoder.

## Evaluation
20 queries, 213 query-paper pairs, labels 0/1/2 (1 or 2 counts as relevant).

| Method | Recall@5 | MRR@5 | nDCG@5 | Median latency |
|---|---|---|---|---|
| BM25 | 0.525 | 0.942 | 0.813 | 1.3 ms |
| Vector | 0.435 | 0.900 | 0.682 | 5.8 ms |
| Hybrid | 0.525 | 0.967 | 0.829 | 8.3 ms |
| Reranked | 0.518 | 0.975 | 0.824 | 224 ms |

**Findings:** hybrid gave the best nDCG@5 and was far better than vector-only. Reranking raised MRR slightly but not nDCG, and was about 27x slower than hybrid.

**Limitations:**
- Only 20 queries, so small differences are noise.
- The judged pool is the top 5 of these four methods, so it favours them, and Recall@5 is relative to that pool.
- Relevance labels were generated with an LLM (Claude); a manual spot-check is pending.
- Latency was measured in-process on a laptop CPU with warm models.
- The embedding model truncates long abstracts (about 256 tokens).
- - Q&A over indexed abstracts with paper-level citations (Gemini); refuses when the papers don't answer

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python scripts/fetch_papers.py --limit 2000
python scripts/index_papers.py
```

## Run
```bash
# Terminal 1
uvicorn app.main:app --port 8000
# Terminal 2
streamlit run frontend/streamlit_app.py
```

Qdrant local mode allows one process at a time, so stop the API before running indexing or evaluation scripts.

## Re-run the evaluation
```bash
python scripts/make_pool.py      # builds eval/labels.csv (keeps existing labels)
# fill in the label column, then:
python scripts/evaluate.py       # writes eval/results.md
```

## Future work
Cited Q&A over full PDFs (RAG), tests, Docker, deployment

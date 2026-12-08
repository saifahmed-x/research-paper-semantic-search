# Research Paper Semantic Search Platform

A semantic search, hybrid retrieval, reranking, evaluation, and RAG Q&A platform over **2,000 arXiv `cs.CL` (Computation and Language)** research papers.

## Tech Stack

- **Language:** Python 3.13
- **Backend API:** FastAPI + Uvicorn
- **Vector Database:** Qdrant (local disk mode during development, server mode in Docker)
- **Embeddings & Reranking:** Sentence Transformers (`all-MiniLM-L6-v2` + cross-encoder reranker)
- **Hybrid Search:** BM25 + dense vector search merged via Reciprocal Rank Fusion (RRF)
- **Frontend UI:** Streamlit
- **RAG Q&A:** Free-tier / local LLM with paper and page citations over 50 full PDFs

## Architecture Note: Qdrant Local Mode

In local disk mode (`QDRANT_PATH=./qdrant_data`), Qdrant locks the storage directory so **only one process can open it at a time**:
- Offline scripts (`scripts/index_papers.py`, `scripts/evaluate.py`, `scripts/index_pdfs.py`) are run while the FastAPI server is stopped.
- At runtime, only FastAPI opens `qdrant_data/`. Streamlit communicates strictly with FastAPI over HTTP.
- In Docker Compose (Stage 9), Qdrant runs as a dedicated server (`QDRANT_URL`), removing the single-process lock.

## Setup (Stage 1)

1. Create and activate the virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Create your local `.env` file from the template (never commit `.env`):

   ```bash
   cp .env.example .env
   ```

## Project Roadmap

1. **Stage 1:** Project setup, virtual environment, dependencies, and config template
2. **Stage 2:** Config module & arXiv `cs.CL` dataset collection (`scripts/fetch_papers.py`)
3. **Stage 3:** Embeddings & local Qdrant indexing (`scripts/index_papers.py`)
4. **Stage 4:** Basic semantic search API (`/health`, `/search`) & Streamlit UI
5. **Stage 5:** Hybrid search (BM25 + vector search with Reciprocal Rank Fusion)
6. **Stage 6:** Cross-encoder reranking
7. **Stage 7:** Evaluation benchmark in `eval/` (50 queries, manual relevance pooling, Recall@5, MRR, nDCG, latency)
8. **Stage 8:** RAG Q&A over 50 full PDFs with paper & page citations (and `"not found"` fallback)
9. **Stage 9:** Automated tests, Docker Compose, and live deployment

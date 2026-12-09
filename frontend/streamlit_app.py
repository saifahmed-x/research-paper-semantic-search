"""Streamlit frontend for the Research Paper Semantic Search Platform."""

import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

MODE_LABELS = {
    "reranked": "Reranked (Hybrid + Cross-Encoder)",
    "hybrid": "Hybrid (BM25 + Vector RRF)",
    "vector": "Vector (Semantic)",
    "bm25": "BM25 (Keyword)",
}

SCORE_LABELS = {
    "reranked": ("Cross-Encoder Score", 3),
    "hybrid": ("RRF Score", 4),
    "vector": ("Cosine Similarity", 3),
    "bm25": ("BM25 Score", 2),
}

st.set_page_config(
    page_title="Research Paper Semantic Search",
    page_icon="📚",
    layout="wide",
)


def fetch_health() -> tuple[dict | None, str | None]:
    """Query the FastAPI /health endpoint."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        response.raise_for_status()
        return response.json(), None
    except requests.RequestException as exc:
        return None, str(exc)


def run_search(
    query: str,
    top_k: int,
    mode: str,
    category: str | None,
    year_from: int | None,
) -> dict:
    """Send a search request to FastAPI POST /search."""
    payload = {
        "query": query,
        "top_k": top_k,
        "mode": mode,
        "category": category or None,
        "year_from": year_from,
    }
    response = requests.post(f"{API_BASE_URL}/search", json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def run_ask(
    question: str,
    category: str | None,
    year_from: int | None,
) -> dict:
    """Send a RAG Q&A request to FastAPI POST /ask."""
    payload = {
        "question": question,
        "category": category or None,
        "year_from": year_from,
    }
    response = requests.post(f"{API_BASE_URL}/ask", json=payload, timeout=45)
    response.raise_for_status()
    return response.json()


def format_authors(authors: list[str], max_authors: int = 5) -> str:
    """Format author names cleanly, truncating long lists."""
    if not authors:
        return "Unknown authors"
    if len(authors) <= max_authors:
        return ", ".join(authors)
    return f"{', '.join(authors[:max_authors])}, et al."


st.title("Research Paper Semantic Search")
st.caption("Keyword (BM25), semantic (vector), and hybrid (RRF) search over arXiv cs.CL papers.")

with st.sidebar:
    st.header("Backend Status")
    health, health_err = fetch_health()
    if health:
        st.success("FastAPI connected")
        st.metric("Indexed Papers", health["indexed_papers"])
        st.caption(f"Collection: `{health['collection']}`")
        st.caption(f"Model: `{health['embedding_model']}`")
    else:
        st.error("FastAPI unreachable")
        st.caption(f"Start the API server at `{API_BASE_URL}`.")
        if health_err:
            st.caption(f"Details: {health_err}")

    st.divider()
    st.header("Search Settings")
    mode = st.radio(
        "Search mode",
        options=["reranked", "hybrid", "vector", "bm25"],
        format_func=lambda m: MODE_LABELS[m],
    )
    top_k = st.slider("Number of results (top-k)", min_value=1, max_value=20, value=5)
    category_input = st.text_input(
        "Category filter (optional)",
        placeholder="e.g., cs.AI or cs.LG",
        help="All papers are in cs.CL; filter for cross-listed categories.",
    )
    use_year_filter = st.checkbox("Filter by minimum publication year")
    year_from = (
        st.number_input("Published year >=", min_value=1990, max_value=2030, value=2025, step=1)
        if use_year_filter
        else None
    )

search_tab, qa_tab = st.tabs(["Search", "Q&A (RAG)"])

with search_tab:
    with st.form("search_form"):
        query = st.text_input(
            "Search query",
            placeholder="e.g., retrieval augmented generation with large language models",
        )
        submitted = st.form_submit_button("Search", type="primary")

    if submitted:
        if not query.strip():
            st.warning("Please enter a search query.")
        else:
            with st.spinner("Searching papers..."):
                try:
                    data = run_search(
                        query=query.strip(),
                        top_k=top_k,
                        mode=mode,
                        category=category_input.strip() or None,
                        year_from=int(year_from) if year_from is not None else None,
                    )
                except requests.HTTPError as exc:
                    detail = exc.response.text if exc.response is not None else str(exc)
                    st.error(f"API error: {detail}")
                except requests.RequestException as exc:
                    st.error(f"Could not reach FastAPI at {API_BASE_URL}: {exc}")
                else:
                    active_mode = data.get("mode", mode)
                    score_label, decimals = SCORE_LABELS.get(active_mode, ("Score", 4))

                    st.info(
                        f"Mode: **{MODE_LABELS.get(active_mode, active_mode)}** | "
                        f"Found **{data['total_results']}** results in **{data['latency_ms']} ms**."
                    )
                    if not data["results"]:
                        st.warning("No matching papers found. Try broadening your filters.")
                    for rank, paper in enumerate(data["results"], start=1):
                        with st.container(border=True):
                            col_title, col_score = st.columns([5, 1])
                            with col_title:
                                st.markdown(f"### {rank}. [{paper['title']}]({paper['url']})")
                            with col_score:
                                st.metric(score_label, f"{paper['score']:.{decimals}f}")

                            cats = ", ".join(paper["categories"])
                            st.caption(
                                f"**ID:** `{paper['id']}` | **Date:** {paper['date']} | "
                                f"**Categories:** {cats}"
                            )
                            st.write(f"**Authors:** {format_authors(paper['authors'])}")
                            with st.expander("Read abstract"):
                                st.write(paper["abstract"])

with qa_tab:
    st.caption("Answers are generated strictly from the top 5 hybrid-retrieved paper abstracts.")
    with st.form("ask_form"):
        question = st.text_input(
            "Ask a research question",
            placeholder="e.g., How does student-aware distillation improve retrieval-augmented generation?",
        )
        ask_submitted = st.form_submit_button("Ask", type="primary")

    if ask_submitted:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving papers and generating answer..."):
                try:
                    qa_data = run_ask(
                        question=question.strip(),
                        category=category_input.strip() or None,
                        year_from=int(year_from) if year_from is not None else None,
                    )
                except requests.HTTPError as exc:
                    detail = exc.response.text if exc.response is not None else str(exc)
                    st.error(f"API error: {detail}")
                except requests.RequestException as exc:
                    st.error(f"Could not reach FastAPI at {API_BASE_URL}: {exc}")
                else:
                    st.markdown("### Answer")
                    st.write(qa_data["answer"])
                    st.caption(f"Latency: {qa_data['latency_ms']} ms")

                    st.markdown("### Sources")
                    for idx, src in enumerate(qa_data["sources"], start=1):
                        with st.container(border=True):
                            st.markdown(f"**[{idx}] [{src['title']}]({src['url']})** (`{src['id']}`)")
                            st.caption(
                                f"Date: {src['date']} | Categories: {', '.join(src['categories'])}"
                            )
                            with st.expander("Read abstract"):
                                st.write(src["abstract"])

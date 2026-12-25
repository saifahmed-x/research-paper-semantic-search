"""Streamlit frontend for ResearchSearch AI (Overview, Search, Method Showdown, Q&A)."""

import json
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "eval" / "results.md"
PAPERS_PATH = ROOT / "data" / "papers.jsonl"
PER_QUERY_PATH = ROOT / "eval" / "per_query.json"
LABELS_PATH = ROOT / "eval" / "labels.csv"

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

METHOD_ORDER = ["bm25", "vector", "hybrid", "reranked"]
METHOD_NAMES = {"bm25": "BM25", "vector": "Vector", "hybrid": "Hybrid", "reranked": "Reranked"}
ACCENT = "#38BDF8"
ACCENT_2 = "#818CF8"
SUCCESS = "#22C55E"

ARCHITECTURE_DOT = """
digraph G {
  rankdir=LR;
  bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#1E293B", fontcolor="#F8FAFC",
        color="#38BDF8", fontname="Helvetica"];
  edge [color="#818CF8", fontcolor="#F8FAFC", fontname="Helvetica"];
  UI [label="Streamlit UI"];
  API [label="FastAPI backend"];
  BM25 [label="BM25 keyword search"];
  QD [label="Qdrant vector search"];
  RRF [label="RRF hybrid fusion"];
  CE [label="Cross-encoder rerank"];
  GEM [label="Gemini grounded Q&A"];
  UI -> API;
  API -> BM25;
  API -> QD;
  BM25 -> RRF [label="top 50"];
  QD -> RRF [label="top 50"];
  RRF -> CE [label="top 30"];
  RRF -> GEM [label="top 5 abstracts"];
}
"""

st.set_page_config(page_title="ResearchSearch AI", page_icon="📚", layout="wide")


# ---------- API helpers ----------
def fetch_health() -> tuple[dict | None, str | None]:
    """Query the FastAPI /health endpoint."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        response.raise_for_status()
        return response.json(), None
    except requests.RequestException as exc:
        return None, str(exc)


def run_search(query: str, top_k: int, mode: str, category: str | None, year_from: int | None) -> dict:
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


def run_ask(question: str, category: str | None, year_from: int | None) -> dict:
    """Send a RAG Q&A request to FastAPI POST /ask."""
    payload = {"question": question, "category": category or None, "year_from": year_from}
    response = requests.post(f"{API_BASE_URL}/ask", json=payload, timeout=90)
    response.raise_for_status()
    return response.json()


def format_authors(authors: list[str], max_authors: int = 5) -> str:
    """Format author names cleanly, truncating long lists."""
    if not authors:
        return "Unknown authors"
    if len(authors) <= max_authors:
        return ", ".join(authors)
    return f"{', '.join(authors[:max_authors])}, et al."


# ---------- Data loaders (real files, no mock data) ----------
@st.cache_data
def load_benchmark() -> tuple[list[dict], int | None]:
    """Read the benchmark table and query count from eval/results.md."""
    rows: list[dict] = []
    n_queries = None
    try:
        text = RESULTS_PATH.read_text(encoding="utf-8")
    except OSError:
        return rows, n_queries
    match = re.search(r"Queries evaluated:\s*(\d+)", text)
    if match:
        n_queries = int(match.group(1))
    for line in text.splitlines():
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) == 6 and parts[0] in METHOD_ORDER:
            try:
                rows.append(
                    {
                        "method": parts[0],
                        "recall": float(parts[1]),
                        "mrr": float(parts[2]),
                        "ndcg": float(parts[3]),
                        "median_ms": float(parts[4]),
                        "p95_ms": float(parts[5]),
                    }
                )
            except ValueError:
                continue
    rows.sort(key=lambda r: METHOD_ORDER.index(r["method"]))
    return rows, n_queries


@st.cache_data
def load_year_counts() -> dict[str, int]:
    """Count papers per publication year from data/papers.jsonl (if present)."""
    counts: Counter = Counter()
    try:
        with PAPERS_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    paper = json.loads(line)
                except json.JSONDecodeError:
                    continue
                raw = paper.get("date") or paper.get("published") or paper.get("published_date") or ""
                year = str(raw)[:4]
                if year.isdigit():
                    counts[year] += 1
    except OSError:
        return {}
    return dict(sorted(counts.items()))


@st.cache_data
def load_per_query() -> list[dict]:
    """Read per-query results saved by scripts/evaluate.py (if present)."""
    try:
        return json.loads(PER_QUERY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


@st.cache_data
def count_labels() -> int | None:
    """Count labelled query-paper pairs in eval/labels.csv (if present)."""
    try:
        with LABELS_PATH.open("r", encoding="utf-8") as f:
            return max(sum(1 for _ in f) - 1, 0)
    except OSError:
        return None


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    """Apply the shared dark chart style."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=50, b=40),
        legend=dict(orientation="h", y=-0.15, x=0),
    )
    return fig


# ---------- Sidebar ----------
health, health_err = fetch_health()
with st.sidebar:
    st.header("Backend Status")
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
        options=["hybrid", "reranked", "vector", "bm25"],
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

# ---------- Header ----------
head_left, head_right = st.columns([4, 1])
with head_left:
    st.title("ResearchSearch AI")
    st.caption(
        "Hybrid semantic search and cited Q&A over 2,000 arXiv cs.CL papers. "
        "BM25 + embeddings + cross-encoder reranking."
    )
with head_right:
    st.write("")
    if health:
        st.success("Backend online")
    else:
        st.error("Backend offline")

overview_tab, search_tab, showdown_tab, eval_tab, qa_tab = st.tabs(
    ["Overview", "Search Engine", "Method Showdown", "Evaluation", "Q&A (RAG)"]
)

# ---------- Tab 1: Overview ----------
with overview_tab:
    bench, n_queries = load_benchmark()
    best = max(bench, key=lambda r: r["ndcg"]) if bench else None

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Indexed papers", f"{health['indexed_papers']:,}" if health else "n/a")
    k2.metric("Retrieval methods", len(METHOD_ORDER))
    k3.metric("Best nDCG@5", f"{best['ndcg']:.4f}" if best else "n/a",
              help=f"Method: {METHOD_NAMES[best['method']]}" if best else None)
    k4.metric("Evaluation queries", n_queries if n_queries else "n/a")

    if not bench:
        st.warning("eval/results.md was not found or could not be read, so benchmark charts are hidden.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            for key, label, color in [
                ("recall", "Recall@5", ACCENT),
                ("mrr", "MRR@5", ACCENT_2),
                ("ndcg", "nDCG@5", SUCCESS),
            ]:
                fig.add_bar(
                    x=[METHOD_NAMES[r["method"]] for r in bench],
                    y=[r[key] for r in bench],
                    name=label,
                    marker_color=color,
                )
            fig.update_layout(barmode="group", title="Retrieval quality by method")
            fig.update_yaxes(range=[0, 1])
            st.plotly_chart(style_fig(fig))
        with c2:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=[r["median_ms"] for r in bench],
                    y=[r["ndcg"] for r in bench],
                    mode="markers+text",
                    text=[METHOD_NAMES[r["method"]] for r in bench],
                    textposition="top center",
                    marker=dict(size=16, color=ACCENT),
                    hovertemplate="%{text}<br>median latency %{x} ms<br>nDCG@5 %{y}<extra></extra>",
                )
            )
            fig.update_layout(title="Quality vs latency trade-off")
            fig.update_xaxes(
                type="log",
                title="Median latency (ms, log scale)",
                tickvals=[1, 10, 100],
                ticktext=["1", "10", "100"],
            )
            fig.update_yaxes(title="nDCG@5", range=[0.6, 0.9])
            st.plotly_chart(style_fig(fig))

    years = load_year_counts()
    if years:
        fig = go.Figure(go.Bar(x=list(years.keys()), y=list(years.values()), marker_color=ACCENT_2))
        fig.update_layout(title="Papers by publication year")
        st.plotly_chart(style_fig(fig, height=280))
    else:
        st.info("Year chart hidden: data/papers.jsonl was not found or has no readable dates.")

    with st.expander("System architecture"):
        st.graphviz_chart(ARCHITECTURE_DOT)
        st.caption("Q&A uses the top 5 hybrid-retrieved abstracts and answers only from them.")

    st.subheader("Key findings")
    if bench:
        by = {r["method"]: r for r in bench}
        slow = by["reranked"]["median_ms"] / by["hybrid"]["median_ms"] if "reranked" in by and "hybrid" in by else None
        st.markdown(
            f"- Hybrid had the highest observed nDCG@5 ({by['hybrid']['ndcg']:.4f}), "
            f"above vector-only ({by['vector']['ndcg']:.4f}).\n"
            f"- Reranked had the highest MRR@5 ({by['reranked']['mrr']:.4f}).\n"
            + (f"- Reranking was about {slow:.0f}x slower than hybrid "
               f"({by['reranked']['median_ms']:.1f} ms vs {by['hybrid']['median_ms']:.1f} ms median).\n" if slow else "")
            + "- Hybrid is the default because of this observed quality and latency trade-off."
        )
        st.caption(
            "Limits: 20 queries, LLM-assisted relevance labels (not manually verified), "
            "latency measured with models already loaded, local execution."
        )

# ---------- Tab 2: Search ----------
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
                        f"**{data['total_results']}** results in **{data['latency_ms']} ms** (this search)."
                    )
                    st.caption("Scores come from different methods and are not comparable across modes.")
                    if not data["results"]:
                        st.warning("No matching papers found. Try broadening your filters.")
                    for rank, paper in enumerate(data["results"], start=1):
                        with st.container(border=True):
                            col_title, col_score = st.columns([5, 1])
                            with col_title:
                                st.markdown(f"### {rank}. [{paper['title']}]({paper['url']})")
                            with col_score:
                                st.metric(score_label, f"{paper['score']:.{decimals}f}")
                            st.caption(
                                f"**Year:** {paper['date'][:4]} | "
                                f"**Categories:** {', '.join(paper['categories'])} | "
                                f"**ID:** `{paper['id']}`"
                            )
                            st.write(f"**Authors:** {format_authors(paper['authors'])}")
                            abstract = paper["abstract"]
                            preview = abstract if len(abstract) <= 300 else abstract[:300].rstrip() + "..."
                            st.write(preview)
                            with st.expander("Read full abstract"):
                                st.write(abstract)
                            st.markdown(f"[Open on arXiv]({paper['url']})")

# ---------- Tab 3: Method Showdown ----------
def overlap_tag(n: int, total: int) -> str:
    """Colored label saying how many methods returned a paper."""
    if total > 1 and n == total:
        return f":green[**In all {total} methods**]"
    if n >= 2:
        return f":blue[**In {n} methods**]"
    return ":gray[Only this method]"


with showdown_tab:
    st.caption(
        "Run one query through all four methods and compare their top 5 results. "
        "The category and year filters in the sidebar apply."
    )
    with st.form("showdown_form"):
        sd_query = st.text_input(
            "Query",
            placeholder="e.g., reducing hallucination in large language models",
            key="sd_query",
        )
        sd_submitted = st.form_submit_button("Run all four methods", type="primary")

    if sd_submitted:
        if not sd_query.strip():
            st.warning("Please enter a query.")
        else:
            outcome: dict[str, dict] = {}
            with st.spinner("Running BM25, vector, hybrid and reranked..."):
                for m in METHOD_ORDER:
                    try:
                        outcome[m] = run_search(
                            query=sd_query.strip(),
                            top_k=5,
                            mode=m,
                            category=category_input.strip() or None,
                            year_from=int(year_from) if year_from is not None else None,
                        )
                    except requests.RequestException as exc:
                        outcome[m] = {"error": str(exc)}
            st.session_state["showdown"] = {"query": sd_query.strip(), "outcome": outcome}

    saved = st.session_state.get("showdown")
    if saved:
        outcome = saved["outcome"]
        ok_methods = [m for m in METHOD_ORDER if "error" not in outcome[m]]
        st.markdown(f"**Query:** {saved['query']}")

        if not ok_methods:
            st.error("All four searches failed. Check that FastAPI is running.")
        else:
            ids_by_method = {m: [p["id"] for p in outcome[m]["results"]] for m in ok_methods}
            counts = Counter(pid for ids in ids_by_method.values() for pid in ids)
            total = len(ok_methods)

            s1, s2, s3 = st.columns(3)
            s1.metric("Unique papers shown", len(counts))
            s2.metric(f"Found by all {total} methods", sum(1 for c in counts.values() if c == total))
            s3.metric("Found by 2 or more methods", sum(1 for c in counts.values() if c >= 2))

            cols = st.columns(4)
            for col, m in zip(cols, METHOD_ORDER):
                with col:
                    st.subheader(METHOD_NAMES[m])
                    if "error" in outcome[m]:
                        st.error(f"Failed: {outcome[m]['error']}")
                        continue
                    st.caption(f"{outcome[m]['latency_ms']} ms (this run)")
                    label, decimals = SCORE_LABELS[m]
                    if not outcome[m]["results"]:
                        st.warning("No results.")
                    for rank, paper in enumerate(outcome[m]["results"], start=1):
                        with st.container(border=True):
                            st.markdown(f"**{rank}.** [{paper['title']}]({paper['url']})")
                            st.caption(f"{label}: {paper['score']:.{decimals}f}")
                            st.markdown(overlap_tag(counts[paper["id"]], total))

            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure(
                    go.Bar(
                        x=[METHOD_NAMES[m] for m in ok_methods],
                        y=[outcome[m]["latency_ms"] for m in ok_methods],
                        text=[f"{outcome[m]['latency_ms']:.1f} ms" for m in ok_methods],
                        textposition="outside",
                        marker_color=ACCENT,
                    )
                )
                fig.update_layout(title="Latency of this run (ms, log scale)")
                fig.update_yaxes(type="log")
                st.plotly_chart(style_fig(fig, height=300))
            with c2:
                matrix = [
                    [len(set(ids_by_method[a]) & set(ids_by_method[b])) for b in ok_methods]
                    for a in ok_methods
                ]
                names = [METHOD_NAMES[m] for m in ok_methods]
                st.markdown("**Shared papers between methods (out of 5)**")
                st.dataframe(pd.DataFrame(matrix, index=names, columns=names))

            st.caption(
                "Scores come from different methods and are not comparable across columns. "
                "Latency includes the HTTP call and varies between runs; the first call to a method can be slower. "
                "Benchmark medians are on the Overview tab."
            )

# ---------- Tab 4: Evaluation ----------
with eval_tab:
    bench, n_queries = load_benchmark()
    if not bench:
        st.warning("eval/results.md was not found or could not be read.")
    else:
        by = {r["method"]: r for r in bench}
        st.subheader("Benchmark results")
        table = pd.DataFrame(
            [
                {
                    "Method": METHOD_NAMES[r["method"]],
                    "Recall@5": r["recall"],
                    "MRR@5": r["mrr"],
                    "nDCG@5": r["ndcg"],
                    "Median latency (ms)": r["median_ms"],
                    "p95 latency (ms)": r["p95_ms"],
                }
                for r in bench
            ]
        )
        st.dataframe(table, hide_index=True)

        with st.expander("What do these metrics mean?"):
            st.markdown(
                "- **Recall@5:** share of all relevant papers (label 1 or 2) that appear in the top 5.\n"
                "- **MRR@5:** 1 divided by the rank of the first relevant paper in the top 5 "
                "(1.0 means a relevant paper is first).\n"
                "- **nDCG@5:** quality of the top 5 order using graded labels 0, 1 and 2; "
                "highly relevant papers near the top score higher.\n"
                "- **Median and p95 latency:** typical and slow-case time for one search "
                "with the models already loaded."
            )

        e1, e2 = st.columns(2)
        with e1:
            fig = go.Figure()
            for key, label, color in [
                ("recall", "Recall@5", ACCENT),
                ("mrr", "MRR@5", ACCENT_2),
                ("ndcg", "nDCG@5", SUCCESS),
            ]:
                fig.add_bar(
                    x=[METHOD_NAMES[r["method"]] for r in bench],
                    y=[r[key] for r in bench],
                    name=label,
                    marker_color=color,
                )
            fig.update_layout(barmode="group", title="Quality metrics by method")
            fig.update_yaxes(range=[0, 1])
            st.plotly_chart(style_fig(fig))
        with e2:
            fig = go.Figure()
            fig.add_bar(
                x=[METHOD_NAMES[r["method"]] for r in bench],
                y=[r["median_ms"] for r in bench],
                name="Median",
                marker_color=ACCENT,
            )
            fig.add_bar(
                x=[METHOD_NAMES[r["method"]] for r in bench],
                y=[r["p95_ms"] for r in bench],
                name="p95",
                marker_color=ACCENT_2,
            )
            fig.update_layout(barmode="group", title="Median vs p95 latency (ms, log scale)")
            fig.update_yaxes(type="log")
            st.plotly_chart(style_fig(fig))

        fig = go.Figure(
            go.Scatter(
                x=[r["p95_ms"] for r in bench],
                y=[r["ndcg"] for r in bench],
                mode="markers+text",
                text=[METHOD_NAMES[r["method"]] for r in bench],
                textposition="top center",
                marker=dict(size=16, color=SUCCESS),
                hovertemplate="%{text}<br>p95 latency %{x} ms<br>nDCG@5 %{y}<extra></extra>",
            )
        )
        fig.update_layout(title="Quality vs p95 latency")
        fig.update_xaxes(
            type="log", title="p95 latency (ms, log scale)",
            tickvals=[1, 10, 100], ticktext=["1", "10", "100"],
        )
        fig.update_yaxes(title="nDCG@5", range=[0.6, 0.9])
        st.plotly_chart(style_fig(fig, height=320))

        st.subheader("Findings")
        slow = by["reranked"]["median_ms"] / by["hybrid"]["median_ms"] if "reranked" in by and "hybrid" in by else None
        fastest = min(bench, key=lambda r: r["median_ms"])
        best_ndcg = max(bench, key=lambda r: r["ndcg"])
        best_mrr = max(bench, key=lambda r: r["mrr"])
        st.markdown(
            f"- {METHOD_NAMES[best_ndcg['method']]} had the highest observed nDCG@5 ({best_ndcg['ndcg']:.4f}).\n"
            f"- {METHOD_NAMES[best_mrr['method']]} had the highest observed MRR@5 ({best_mrr['mrr']:.4f}).\n"
            + (f"- Reranking was about {slow:.0f}x slower than hybrid at the median.\n" if slow else "")
            + f"- {METHOD_NAMES[fastest['method']]} was the fastest ({fastest['median_ms']:.2f} ms median).\n"
            "- Hybrid is the default because of the observed quality and latency trade-off."
        )

    st.subheader("Per-query results")
    per_query = load_per_query()
    if not per_query:
        st.info(
            "Per-query results not found. Stop the FastAPI server, run "
            "`python scripts/evaluate.py`, then start the server again."
        )
    else:
        queries_list = list(dict.fromkeys(r["query"] for r in per_query))
        lookup = {(r["method"], r["query"]): r for r in per_query}
        z = [
            [lookup.get((m, q), {}).get("ndcg") for m in METHOD_ORDER]
            for q in queries_list
        ]
        short = [q if len(q) <= 55 else q[:52] + "..." for q in queries_list]
        fig = go.Figure(
            go.Heatmap(
                z=z,
                x=[METHOD_NAMES[m] for m in METHOD_ORDER],
                y=short,
                zmin=0,
                zmax=1,
                colorscale="Blues",
                hovertemplate="%{y}<br>%{x}: nDCG@5 %{z}<extra></extra>",
            )
        )
        fig.update_layout(title="nDCG@5 for each query and method")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style_fig(fig, height=max(360, 26 * len(queries_list) + 100)))

        chosen = st.selectbox("Inspect one query", queries_list)
        detail = pd.DataFrame(
            [
                {
                    "Method": METHOD_NAMES[m],
                    "Recall@5": lookup[(m, chosen)]["recall"],
                    "MRR@5": lookup[(m, chosen)]["mrr"],
                    "nDCG@5": lookup[(m, chosen)]["ndcg"],
                    "Latency (ms)": lookup[(m, chosen)]["latency_ms"],
                    "Top 5 paper IDs": ", ".join(lookup[(m, chosen)]["top_ids"]),
                }
                for m in METHOD_ORDER
                if (m, chosen) in lookup
            ]
        )
        st.dataframe(detail, hide_index=True)

    st.subheader("Honest limitations")
    n_labels = count_labels()
    st.markdown(
        f"- Only {n_queries if n_queries else 'a small number of'} evaluation queries"
        + (f" and {n_labels} labelled query-paper pairs.\n" if n_labels else ".\n")
        + "- Relevance labels are LLM-assisted and have not been manually verified.\n"
        "- Judgments are pooled: only papers retrieved by the methods were labelled.\n"
        "- Latency was measured with models already loaded, on a local machine.\n"
        "- No statistical significance testing; differences are observed values only.\n"
        "- No automated tests yet."
    )

# ---------- Tab 5: Q&A (unchanged behavior, clearer notes) ----------
with qa_tab:
    st.caption(
        "Answers are generated only from the top 5 hybrid-retrieved paper abstracts. "
        "Citations refer to whole abstracts, not full-text passages. "
        "Each question is answered independently."
    )
    with st.form("ask_form"):
        question = st.text_input(
            "Ask a research question",
            placeholder="e.g., How does sparse autoencoder gating reduce vision-language hallucination?",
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
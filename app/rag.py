"""RAG Q&A over retrieved paper abstracts using the Gemini REST API."""

import re

import requests

from app.config import settings

FALLBACK_ANSWER = "I could not find this in the indexed papers."
GEMINI_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


class RAGError(Exception):
    """Safe error raised when the LLM call fails without leaking credentials."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def build_rag_prompt(question: str, sources: list[dict]) -> str:
    """Build a strict grounded Q&A prompt with numbered sources [1]-[N]."""
    formatted_sources = []
    for idx, paper in enumerate(sources, start=1):
        formatted_sources.append(
            f"[{idx}] Title: {paper.get('title', '')}\n"
            f"arXiv ID: {paper.get('id', '')}\n"
            f"Abstract: {paper.get('abstract', '')}"
        )

    sources_block = "\n\n".join(formatted_sources)
    return (
        "You are a research assistant answering questions strictly from the numbered "
        "research paper sources below.\n\n"
        "Rules:\n"
        "- Answer ONLY using facts explicitly stated in the sources.\n"
        "- Cite supporting sources inline as [1], [2], etc.\n"
        "- Do not invent citations or use outside knowledge.\n"
        f'- If the sources do not support an answer, reply exactly: "{FALLBACK_ANSWER}"\n\n'
        f"Question: {question}\n\n"
        f"Sources:\n{sources_block}\n\n"
        "Answer:"
    )


def sanitize_citations(answer: str, num_sources: int) -> str:
    """Remove any [n] citations that do not point to a valid source 1..num_sources."""

    def _replace(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        return match.group(0) if 1 <= idx <= num_sources else ""

    cleaned = re.sub(r"\[(\d+)\]", _replace, answer)
    cleaned = re.sub(r" {2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned.strip()


def call_gemini(prompt: str, timeout_seconds: int = 30) -> str:
    """Call Gemini generateContent REST API using key and model from settings."""
    api_key = settings.gemini_api_key.strip()
    if not api_key:
        raise RAGError(
            "GEMINI_API_KEY is not set in .env. Add a valid key to use /ask.",
            status_code=503,
        )

    model = settings.gemini_model.strip() or "gemini-2.5-flash"
    url = GEMINI_ENDPOINT_TEMPLATE.format(model=model)
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1},
    }

    try:
        response = requests.post(
            url, headers=headers, json=body, timeout=timeout_seconds
        )
    except requests.Timeout as exc:
        raise RAGError("Gemini API request timed out.", status_code=504) from exc
    except requests.RequestException as exc:
        raise RAGError(
            f"Gemini API network error: {type(exc).__name__}", status_code=502
        ) from exc

    if response.status_code >= 400:
        raise RAGError(
            f"Gemini API returned HTTP {response.status_code}.",
            status_code=502,
        )

    try:
        data = response.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RAGError(
            "Unexpected response format from Gemini API.", status_code=502
        ) from exc

    return text.strip()


def answer_question(question: str, sources: list[dict]) -> str:
    """Generate a citation-checked answer grounded in retrieved papers."""
    if not sources:
        return FALLBACK_ANSWER

    prompt = build_rag_prompt(question, sources)
    raw_answer = call_gemini(prompt)
    cleaned = sanitize_citations(raw_answer, len(sources))
    return cleaned or FALLBACK_ANSWER

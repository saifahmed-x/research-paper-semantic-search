"""RAG Q&A over retrieved paper abstracts using the Gemini REST API."""

import argparse
import re

import requests

from app.config import settings

FALLBACK_ANSWER = "I could not find this in the indexed papers."
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"
GEMINI_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


class RAGError(Exception):
    """Safe error raised when the LLM call fails without leaking credentials."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _resolve_gemini_model() -> str:
    """Return configured Gemini model name, stripping any leading 'models/' prefix."""
    model = (settings.gemini_model or "").strip() or DEFAULT_GEMINI_MODEL
    if model.startswith("models/"):
        model = model[len("models/") :]
    return model or DEFAULT_GEMINI_MODEL


def _extract_error_detail(response: requests.Response, api_key: str) -> str:
    """Extract first 300 chars of Google's error message with any API key redacted."""
    raw_msg = ""
    try:
        err_obj = response.json()
        if isinstance(err_obj, dict):
            raw_msg = str(err_obj.get("error", {}).get("message") or "")
    except ValueError:
        raw_msg = ""

    if not raw_msg:
        raw_msg = response.text or ""

    clean_msg = " ".join(raw_msg.split())
    if api_key:
        clean_msg = clean_msg.replace(api_key, "[REDACTED]")
    return clean_msg[:300]


def _extract_reply_text(data: dict) -> str:
    """Safely join text parts from the first candidate or raise a clear RAGError."""
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        block_reason = (data.get("promptFeedback") or {}).get("blockReason")
        if block_reason:
            raise RAGError(
                f"Gemini returned no candidates (blockReason={block_reason}).",
                status_code=502,
            )
        raise RAGError("Gemini returned empty candidates.", status_code=502)

    candidate = candidates[0] if isinstance(candidates[0], dict) else {}
    finish_reason = candidate.get("finishReason")
    parts = (candidate.get("content") or {}).get("parts")

    texts: list[str] = []
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str) and text.strip():
                    texts.append(text.strip())

    joined = "\n".join(texts).strip()
    if not joined:
        if finish_reason:
            raise RAGError(
                f"Gemini reply contained no text (finishReason={finish_reason}).",
                status_code=502,
            )
        raise RAGError("Gemini reply contained no text.", status_code=502)

    return joined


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


def call_gemini_with_status(prompt: str, timeout_seconds: int = 60) -> tuple[int, str]:
    """Call Gemini generateContent REST API and return (http_status, reply_text)."""
    api_key = settings.gemini_api_key.strip()
    if not api_key:
        raise RAGError(
            "GEMINI_API_KEY is not set in .env. Add a valid key to use /ask.",
            status_code=503,
        )

    model = _resolve_gemini_model()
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

    if response.status_code != 200:
        detail = _extract_error_detail(response, api_key)
        msg = f"Gemini API returned HTTP {response.status_code}"
        if detail:
            msg = f"{msg}: {detail}"
        raise RAGError(msg, status_code=502)

    try:
        data = response.json()
    except ValueError as exc:
        raise RAGError("Gemini API returned invalid JSON.", status_code=502) from exc

    return response.status_code, _extract_reply_text(data)


def call_gemini(prompt: str, timeout_seconds: int = 60) -> str:
    """Call Gemini generateContent REST API and return the reply text."""
    _, text = call_gemini_with_status(prompt, timeout_seconds=timeout_seconds)
    return text


def answer_question(question: str, sources: list[dict]) -> str:
    """Generate a citation-checked answer grounded in retrieved papers."""
    if not sources:
        return FALLBACK_ANSWER

    prompt = build_rag_prompt(question, sources)
    raw_answer = call_gemini(prompt)
    cleaned = sanitize_citations(raw_answer, len(sources))
    return cleaned or FALLBACK_ANSWER


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini RAG helper utilities.")
    parser.add_argument(
        "--check",
        action="store_true",
        help='Send "Reply with OK" to Gemini and print HTTP status and reply.',
    )
    args = parser.parse_args()

    if args.check:
        try:
            status, reply = call_gemini_with_status("Reply with OK")
        except RAGError as exc:
            print(f"Error: {exc}")
            raise SystemExit(1) from exc
        print(f"HTTP Status: {status}")
        print(f"Reply: {reply}")


if __name__ == "__main__":
    main()

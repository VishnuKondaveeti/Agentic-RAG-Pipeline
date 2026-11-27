"""
Grounded Q&A agent: retrieves chunks, asks Gemini for a JSON-structured
answer with citations, validates citations against retrieved chunk_ids,
and reports abstention when evidence is insufficient.
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from .ingestion import get_retriever

load_dotenv()

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a grounded Q&A assistant. You MUST answer ONLY from the retrieved passages below.

RULES:
1. If the passages do NOT contain enough information to answer the question, you MUST abstain.
2. Every claim in your answer must cite at least one passage by its exact chunk_id from the retrieved passages.
3. Do NOT fabricate facts, numbers, or chunk_ids.
4. Reply in **strict JSON** only (no markdown fences, no extra keys):

If you CAN answer:
{"answer": "<concise grounded answer>", "abstained": false, "citations": [{"chunk_id": "<exact chunk_id>", "snippet": "<short verbatim quote>"}]}

If you CANNOT answer:
{"answer": "I don't have enough information to answer this question.", "abstained": true, "citations": []}
"""

DEFAULT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_FLASH_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.0-flash",
]
RETRY_BACKOFF_SECONDS = 1.5

RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "abstained": {"type": "boolean"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "snippet": {"type": "string"},
                },
                "required": ["chunk_id", "snippet"],
            },
        },
    },
    "required": ["answer", "abstained", "citations"],
}


def _build_user_prompt(query: str, passages: List[Dict]) -> str:
    parts = ["Retrieved passages:\n"]
    for p in passages:
        parts.append(
            f'[chunk_id={p["chunk_id"]}] (source={p["source"]}, page={p["page"]})\n'
            f'{p["text"]}\n'
        )
    parts.append(f"\nQuestion: {query}")
    return "\n".join(parts)


def _get_llm(
    model: Optional[str] = None, timeout: Optional[int] = None
) -> ChatGoogleGenerativeAI:
    load_dotenv(override=False)
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("GOOGLE_API_KEY is missing or unset in .env.")

    chosen_model = (model or os.getenv("LLM_MODEL", DEFAULT_MODEL)).strip() or DEFAULT_MODEL
    t = timeout or int(os.getenv("LLM_TIMEOUT", "30"))
    kwargs: Dict[str, Any] = {
        "model": chosen_model,
        "google_api_key": api_key,
        "timeout": t,
        "max_retries": 1,
        "response_mime_type": "application/json",
        "response_schema": RESPONSE_SCHEMA,
    }
    if "flash-lite" not in chosen_model.lower():
        kwargs["temperature"] = 0
    return ChatGoogleGenerativeAI(**kwargs)


def _is_transient_unavailable(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("503", "unavailable", "high demand", "overloaded", "resource_exhausted")
    )


def _is_model_not_found(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "404" in msg or "not_found" in msg


def _candidate_models(primary_model: str) -> List[str]:
    clean = primary_model.removeprefix("models/").strip() or DEFAULT_MODEL
    candidates = [clean]
    for m in FALLBACK_FLASH_MODELS:
        if m not in candidates:
            candidates.append(m)
    return candidates


def _extract_response_text(content: Any) -> str:
    """Normalize LangChain AIMessage.content (str or Gemini content-block list)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict):
                # Ignore thinking blocks; keep text blocks
                if item.get("type") in (None, "text") and "text" in item:
                    chunks.append(str(item["text"]))
        return "\n".join(chunks).strip()
    return str(content or "").strip()


def _safe_parse(text: str) -> Optional[dict]:
    """Parse JSON from raw LLM output, tolerating markdown fences and framing prose."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE | re.MULTILINE)
    cleaned = re.sub(r"```\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.strip()

    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    for candidate in candidates:
        try:
            obj = json.loads(candidate, strict=False)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


class AgenticRAG:
    """Stateless grounded Q&A agent backed by ChromaDB + Gemini."""

    def __init__(self, llm=None, retriever=None, k: int = 3):
        self._allow_model_fallback = llm is None or isinstance(
            llm, ChatGoogleGenerativeAI
        )
        self.llm = llm or _get_llm()
        self._custom_retriever = retriever
        self.k = k

    def _invoke_with_fallback(self, messages: List[Any]) -> str:
        """Invoke LLM, retrying once on 503/UNAVAILABLE and falling back to alternate Flash models."""
        try:
            resp = self.llm.invoke(messages)
            return _extract_response_text(resp.content)
        except Exception as exc:
            last_exc = exc
            if _is_transient_unavailable(exc):
                time.sleep(RETRY_BACKOFF_SECONDS)
                try:
                    resp = self.llm.invoke(messages)
                    return _extract_response_text(resp.content)
                except Exception as retry_exc:
                    last_exc = retry_exc
                    if not (
                        _is_transient_unavailable(retry_exc)
                        or _is_model_not_found(retry_exc)
                    ):
                        raise retry_exc
            elif not _is_model_not_found(exc):
                raise exc

            if not self._allow_model_fallback:
                raise last_exc

            primary = getattr(self.llm, "model", None) or os.getenv(
                "LLM_MODEL", DEFAULT_MODEL
            )
            for alt_model in _candidate_models(primary)[1:]:
                try:
                    alt_llm = _get_llm(model=alt_model)
                    resp = alt_llm.invoke(messages)
                    return _extract_response_text(resp.content)
                except Exception as alt_exc:
                    last_exc = alt_exc
                    if (
                        _is_transient_unavailable(alt_exc)
                        or _is_model_not_found(alt_exc)
                    ):
                        continue
                    raise alt_exc

            raise last_exc

    def run(self, query: str) -> Dict[str, Any]:
        t0 = time.perf_counter()

        # 1. Retrieve
        try:
            retriever = self._custom_retriever or get_retriever(k=self.k)
            docs = retriever.invoke(query)
        except Exception as exc:
            return {
                "answer": f"Retrieval error: {exc}",
                "abstained": True,
                "citations": [],
                "retrieved_passages": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        passages: List[Dict[str, Any]] = []
        for d in docs or []:
            passages.append(
                {
                    "chunk_id": d.metadata.get("chunk_id", "unknown"),
                    "source": d.metadata.get("source", "unknown"),
                    "page": d.metadata.get("page", "?"),
                    "text": d.page_content,
                }
            )

        if not passages:
            return {
                "answer": "No documents have been uploaded yet.",
                "abstained": True,
                "citations": [],
                "retrieved_passages": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        # 2. Ask LLM (with 503 retry + Flash model fallback)
        user_msg = _build_user_prompt(query, passages)
        try:
            raw = self._invoke_with_fallback(
                [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_msg)]
            )
        except Exception as exc:
            err_str = str(exc)
            is_timeout = isinstance(exc, TimeoutError) or any(
                tok in err_str.lower()
                for tok in ("timeout", "timed out", "deadline_exceeded", "504")
            )
            prefix = "LLM provider timed out" if is_timeout else "LLM provider error"
            return {
                "answer": f"{prefix}: {err_str}",
                "abstained": True,
                "citations": [],
                "retrieved_passages": passages,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        # 3. Parse JSON
        parsed = _safe_parse(raw)
        if parsed is None:
            return {
                "answer": "Model returned malformed JSON. Raw: " + raw[:300],
                "abstained": True,
                "citations": [],
                "retrieved_passages": passages,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        # 4. Validate citations against retrieved chunk_ids
        retrieved_ids = {p["chunk_id"] for p in passages}
        raw_citations = parsed.get("citations")
        if not isinstance(raw_citations, list):
            raw_citations = []

        valid_citations: List[Dict[str, str]] = []
        for c in raw_citations:
            if isinstance(c, dict) and c.get("chunk_id") in retrieved_ids:
                valid_citations.append(
                    {
                        "chunk_id": c["chunk_id"],
                        "snippet": str(c.get("snippet", "")).strip(),
                    }
                )

        abstained = bool(parsed.get("abstained", False))
        answer = str(parsed.get("answer", "")).strip()

        if abstained:
            valid_citations = []
            if not answer:
                answer = "I don't have enough information to answer this question."
        elif raw_citations and not valid_citations:
            # All returned citations referenced non-retrieved/hallucinated chunk_ids
            abstained = True
            answer = (
                "Abstained: model citations could not be verified against "
                "retrieved passages."
            )

        return {
            "answer": answer,
            "abstained": abstained,
            "citations": valid_citations,
            "retrieved_passages": passages,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

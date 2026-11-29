"""Grounded answer composition: Groq summary + verified quotes, with local fallback."""
from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass

import httpx


class GenerationUnavailable(Exception):
    pass


STOPWORDS = {
    "a", "an", "the", "and", "or", "to", "of", "in", "on", "for", "is", "are", "was",
    "were", "be", "been", "being", "as", "at", "by", "with", "from", "that", "this",
    "these", "those", "it", "its", "into", "about", "how", "what", "why", "when",
    "where", "which", "who", "do", "does", "did", "can", "could", "should", "would",
    "i", "my", "me", "we", "our", "you", "your",
}


@dataclass(frozen=True)
class ComposedAnswer:
    summary: str
    excerpts: list  # list[tuple[chunk, quote]]
    coverage: str  # supported | partial | unavailable
    source: str  # groq | extractive


def normalize_match(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = text.replace("\u2010", "-").replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"(\w)\s*-\s+(\w)", r"\1\2", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def clean_display(text: str) -> str:
    """Readable quote for the UI while remaining faithful to source wording."""
    text = text.replace("\u00ad", "")
    text = re.sub(r"(\w)\s*-\s+(\w)", r"\1\2", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1}


def locate_quote(quote: str, passage: str) -> str | None:
    if not quote or not passage:
        return None
    raw = quote.strip()
    if raw in passage:
        return raw
    norm_passage = normalize_match(passage)
    norm_quote = normalize_match(raw)
    if len(norm_quote) < 20:
        return None
    if norm_quote not in norm_passage:
        trimmed = re.sub(r"[\s\.\!\?;:]+$", "", norm_quote)
        if len(trimmed) >= 20 and trimmed in norm_passage:
            norm_quote = trimmed
        else:
            return None
    words = passage.split()
    target = norm_quote
    for start in range(len(words)):
        built = []
        for end in range(start + 1, len(words) + 1):
            built.append(words[end - 1])
            span = " ".join(built)
            norm_span = normalize_match(span)
            if norm_span == target:
                return span
            if len(norm_span) > len(target) + 24:
                break
            if not target.startswith(norm_span) and norm_span not in target:
                break
    parts = target.split()
    if len(parts) < 3:
        return None
    head, tail = parts[0], parts[-1]
    low = passage.lower()
    for match in re.finditer(re.escape(head), low):
        i = match.start()
        j = low.find(tail, i + len(head))
        if j < 0:
            continue
        candidate = passage[i:j + len(tail)]
        if normalize_match(candidate) == target and 20 <= len(candidate) <= 650:
            return candidate
    return None


def sentences_from(text: str) -> list[str]:
    parts = re.split(r"(?<=[\.\!\?])\s+|\n+", text.strip())
    out = []
    for part in parts:
        piece = clean_display(part)
        # Drop heading crumbs / figure labels that are not real answers.
        if len(piece) < 40:
            continue
        if re.fullmatch(r"[\w\s\-–—:,/]{0,80}Figure\s+\d+.*", piece, re.IGNORECASE):
            continue
        out.append(piece if piece in text else (locate_quote(piece, text) or piece))
    if not out and len(text.strip()) >= 40:
        out.append(text.strip()[:650])
    return out


def score_sentence(question: str, sentence: str, hit_score: float = 0.0) -> float:
    q = content_tokens(question)
    s = content_tokens(sentence)
    if not q or not s:
        return 0.0
    overlap = len(q & s)
    recall = overlap / max(len(q), 1)
    precision = overlap / max(len(s), 1)
    score = (2.0 * overlap) + (3.0 * recall) + precision + (0.2 * hit_score)
    ql = question.lower()
    sl = sentence.lower()
    for term, bonus in (
        ("maintenance", 3.0),
        ("cold", 3.0),
        ("weather", 2.0),
        ("range", 2.0),
        ("charg", 2.0),
        ("temperature", 2.5),
    ):
        if term in ql and term in sl:
            score += bonus
    # Penalize TOC / label-like debris.
    if sentence.count(" ") < 8:
        score -= 2.0
    if re.search(r"figure\s+\d+", sl):
        score -= 3.0
    return score


def extractive_select(question: str, hits, limit: int = 3) -> list[tuple]:
    scored = []
    for hit in hits:
        chunk = hit.chunk
        for sentence in sentences_from(chunk.text):
            exact = sentence if sentence in chunk.text else locate_quote(sentence, chunk.text)
            if exact is None:
                # Allow cleaned display form only if normalized match exists.
                exact = locate_quote(clean_display(sentence), chunk.text)
            if exact is None or not (25 <= len(exact) <= 650):
                continue
            scored.append((
                score_sentence(question, exact, float(getattr(hit, "semantic", 0.0))),
                chunk,
                exact,
            ))
    scored.sort(key=lambda row: (-row[0], row[2]))
    result, seen_pages, seen_quotes = [], set(), set()
    best_score = scored[0][0] if scored else 0.0
    for score, chunk, quote in scored:
        if best_score >= 2 and score < max(1.2, 0.35 * best_score):
            continue
        key_page = (chunk.document_id, chunk.page)
        if quote in seen_quotes or key_page in seen_pages:
            continue
        result.append((chunk, quote))
        seen_quotes.add(quote)
        seen_pages.add(key_page)
        if len(result) >= limit:
            break
    return result


def coverage_for(question: str, excerpts: list[tuple]) -> str:
    if not excerpts:
        return "unavailable"
    scores = [score_sentence(question, quote) for _, quote in excerpts]
    top = max(scores) if scores else 0.0
    if top >= 4.0:
        return "supported"
    if top >= 2.0:
        return "partial"
    return "unavailable"


def local_summary(question: str, excerpts: list[tuple], coverage: str) -> str:
    corpus = (
        "The indexed source is the DOE/NREL Plug-In Electric Vehicle Handbook for "
        "Consumers (February 2015)—historical consumer guidance, not a current "
        "model-specific service manual."
    )
    if coverage == "unavailable" or not excerpts:
        return (
            f"{corpus} It does not appear to contain a direct answer to this question. "
            "Please consult a current official manual or a certified technician for "
            "up-to-date guidance."
        )
    cleaned = [clean_display(quote) for _, quote in excerpts[:2]]
    lead = cleaned[0]
    if coverage == "partial":
        return (
            f"{corpus} The handbook only partially addresses this. Closest supported "
            f"points: {lead}"
            + (f" Also: {cleaned[1]}" if len(cleaned) > 1 else "")
        )
    return (
        f"Based on the indexed 2015 DOE consumer handbook: {lead}"
        + (f" {cleaned[1]}" if len(cleaned) > 1 else "")
    )


def summary_supported_by_passages(summary: str, passages: list[str]) -> bool:
    if not summary or len(summary.strip()) < 40:
        return False
    # Reject obvious instruction leakage / empty refusals without substance.
    low = summary.lower()
    if "as an ai" in low:
        return False
    s_tokens = content_tokens(summary)
    if len(s_tokens) < 6:
        return False
    p_tokens = set()
    for passage in passages:
        p_tokens |= content_tokens(passage)
    if not p_tokens:
        return False
    overlap = len(s_tokens & p_tokens) / max(len(s_tokens), 1)
    return overlap >= 0.28


def validate_selection(payload, hits):
    if not isinstance(payload, dict) or "excerpts" not in payload:
        raise ValueError("Expected excerpts object")
    excerpts = payload["excerpts"]
    if not isinstance(excerpts, list) or len(excerpts) > 8:
        raise ValueError("Expected excerpt list")
    if len(excerpts) == 0:
        return []
    allowed = {hit.chunk.id: hit.chunk for hit in hits}
    all_chunks = [hit.chunk for hit in hits]
    result, seen = [], set()
    for row in excerpts:
        if not isinstance(row, dict):
            continue
        source_id, quote = row.get("source_id"), row.get("quote")
        if not isinstance(source_id, str) or not isinstance(quote, str):
            continue
        quote = quote.strip()
        chunk = allowed.get(source_id)
        exact = locate_quote(quote, chunk.text) if chunk is not None else None
        if exact is None:
            for candidate in all_chunks:
                exact = locate_quote(quote, candidate.text)
                if exact is not None:
                    chunk = candidate
                    break
        if chunk is None or exact is None or not (25 <= len(exact) <= 650):
            continue
        key = (chunk.id, exact)
        if key not in seen:
            result.append((chunk, exact))
            seen.add(key)
        if len(result) >= 4:
            break
    if not result:
        raise ValueError("Unverified quote")
    return result


def _uses_reasoning(model: str) -> bool:
    name = (model or "").lower()
    return "gpt-oss" in name or "qwen3" in name or "qwq" in name or "deepseek-r1" in name


def _instruction_text() -> str:
    return (
        "You answer ONLY from the supplied EV handbook passages. "
        "The corpus is a February 2015 DOE consumer handbook (historical). "
        "Return JSON with keys summary, coverage, excerpts. "
        "coverage must be one of: supported, partial, unavailable. "
        "summary: 2-5 plain sentences for the user. If coverage is unavailable, "
        "explicitly say the 2015 handbook does not answer this and avoid inventing facts. "
        "If partial/supported, the summary must stay faithful to the passages. "
        "excerpts: 1-3 objects {source_id, quote} where quote is an EXACT contiguous "
        "copy from a passage text (25-650 chars). Use passage source_id values. "
        "Do not repair hyphenation inside quotes. No markdown."
    )


def _build_messages(question, hits, *, system_role: bool):
    payload = json.dumps({
        "question": question,
        "corpus": "DOE/NREL PEV Handbook for Consumers, February 2015",
        "passages": [
            {
                "source_id": h.chunk.id,
                "text": h.chunk.text,
                "audience": h.chunk.role,
                "page": h.chunk.page,
            }
            for h in hits
        ],
    })
    if system_role:
        return [
            {"role": "system", "content": _instruction_text()},
            {"role": "user", "content": payload},
        ]
    return [{"role": "user", "content": _instruction_text() + "\n\nINPUT:\n" + payload}]


def _request_variants(model: str, question, hits):
    tokens = int(os.getenv("GROQ_MAX_TOKENS", "4096"))
    effort = os.getenv("GROQ_REASONING_EFFORT", "low")
    reasoning = _uses_reasoning(model)
    base = {
        "model": model,
        "temperature": 0,
        "max_completion_tokens": tokens,
        "response_format": {"type": "json_object"},
    }
    body = {
        **base,
        "messages": _build_messages(question, hits, system_role=not reasoning),
    }
    if reasoning:
        body["reasoning_effort"] = effort
        body["reasoning_format"] = "hidden"
    yield body
    # Fallback without reasoning_format.
    body2 = {
        **base,
        "messages": _build_messages(question, hits, system_role=True),
    }
    if reasoning:
        body2["reasoning_effort"] = effort
    yield body2
    # Final plain JSON object, user-only message.
    yield {
        **base,
        "messages": _build_messages(question, hits, system_role=False),
    }


def _extract_json_object(content: str):
    text = (content or "").strip()
    if not text:
        raise ValueError("empty")
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def compose_local(question: str, hits) -> ComposedAnswer:
    excerpts = extractive_select(question, hits)
    coverage = coverage_for(question, excerpts)
    return ComposedAnswer(
        summary=local_summary(question, excerpts, coverage),
        excerpts=excerpts,
        coverage=coverage,
        source="extractive",
    )


def _parse_composed(content: str, question: str, hits) -> ComposedAnswer:
    payload = _extract_json_object(content)
    if not isinstance(payload, dict):
        raise ValueError("invalid payload")
    coverage = str(payload.get("coverage") or "partial").strip().lower()
    if coverage not in {"supported", "partial", "unavailable"}:
        coverage = "partial"
    summary = payload.get("summary")
    if not isinstance(summary, str):
        summary = ""
    summary = re.sub(r"\s+", " ", summary).strip()
    excerpts_payload = {"excerpts": payload.get("excerpts") or []}
    try:
        excerpts = validate_selection(excerpts_payload, hits) if excerpts_payload["excerpts"] else []
    except ValueError:
        excerpts = []
    passages = [h.chunk.text for h in hits]
    if coverage != "unavailable":
        if not excerpts:
            raise ValueError("missing verified excerpts")
        if not summary_supported_by_passages(summary, passages + [q for _, q in excerpts]):
            # Keep verified quotes; rebuild a faithful summary locally.
            coverage = coverage_for(question, excerpts)
            summary = local_summary(question, excerpts, coverage)
    else:
        if not summary or "2015" not in summary and "handbook" not in summary.lower():
            summary = local_summary(question, excerpts, "unavailable")
        if not excerpts:
            excerpts = extractive_select(question, hits, limit=2)
    return ComposedAnswer(summary=summary, excerpts=excerpts, coverage=coverage, source="groq")


class GroqGenerator:
    def __init__(self, transport=None, sleep=time.sleep):
        self.transport = transport
        self.sleep = sleep

    def select(self, question, hits):
        """Backward-compatible: return excerpt tuples only."""
        composed = self.compose(question, hits)
        return composed.excerpts

    def compose(self, question, hits) -> ComposedAnswer:
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise GenerationUnavailable("missing_key")
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        last_error = "provider_error"
        with httpx.Client(timeout=httpx.Timeout(60, connect=10),
                          transport=self.transport) as client:
            for body in _request_variants(model, question, hits):
                for attempt in range(3):
                    try:
                        response = client.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {key}"},
                            json=body,
                        )
                        transient = (
                            response.status_code in (408, 429)
                            or response.status_code >= 500
                        )
                        if transient and attempt < 2:
                            try:
                                delay = float(
                                    response.headers.get("retry-after", 2 ** attempt)
                                )
                            except ValueError:
                                delay = 2 ** attempt
                            self.sleep(min(max(delay, 0), 8) + random.uniform(0, 0.25))
                            continue
                        if response.status_code in (401, 403):
                            raise GenerationUnavailable("invalid_key")
                        if response.status_code == 400:
                            last_error = "provider_error"
                            break
                        if response.is_error:
                            raise GenerationUnavailable("provider_error")
                        choice = response.json()["choices"][0]
                        message = choice.get("message") or {}
                        content = message.get("content") or ""
                        if not str(content).strip():
                            last_error = "empty_response"
                            break
                        try:
                            return _parse_composed(content, question, hits)
                        except (TypeError, ValueError, json.JSONDecodeError, KeyError):
                            last_error = "unverified_response"
                            break
                    except GenerationUnavailable:
                        raise
                    except httpx.RequestError:
                        if attempt == 2:
                            raise GenerationUnavailable("provider_unreachable") from None
                        self.sleep(2 ** attempt)
                    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
                        last_error = "unverified_response"
                        break
        raise GenerationUnavailable(last_error)

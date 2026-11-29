import re

from .config import DISCLAIMER, FALLBACK, SAFETY, thresholds
from .generation import GenerationUnavailable, GroqGenerator, extractive_select
from .retrieval import is_confident


def safety_note(question, hits=()):
    text = question + " " + " ".join(hit.chunk.text for hit in hits)
    risky = re.search(
        r"high[\s-]?voltage|\bHV\b|air[\s-]?bag|battery|batteries|orange|"
        r"flood|submerg|smoke|fire|electrocut|traction|inverter|pretensioner",
        text, re.IGNORECASE,
    )
    return SAFETY if risky else None


def unsupported_specificity(question, hits):
    # With no owner/service manuals, don't pretend generic evidence supports model repairs.
    specific = re.search(
        r"\b(?:tesla|nissan|hyundai|kia|ford|bmw|rivian|volkswagen|toyota|"
        r"chevrolet|chevy|bolt|leaf|ioniq|model [3sxy]|20\d{2}|[pcbu][0-3][a-f0-9]{3}|"
        r"torque|wiring|pinout|vin)\b", question, re.IGNORECASE,
    )
    recall = "recall" in question.lower()
    if specific and not (
        recall and any(h.chunk.document_id == "nhtsa-recalls" for h in hits[:3])
        and re.search(r"bolt|chevrolet|chevy", question, re.IGNORECASE)
        and re.search(r"\b2020\b", question)
        and not re.search(r"\b20(?!20)\d{2}\b", question)
    ):
        return True
    # These historical general documents cannot establish current prices or legal status.
    return bool(re.search(r"\b(today|latest|live|current (?:price|recall|law|tax|model))\b",
                          question, re.IGNORECASE))


def citation(chunk, quote):
    return {
        "source_id": chunk.id, "document_id": chunk.document_id,
        "document": chunk.document_name, "page": chunk.page, "quote": quote,
        "url": chunk.url, "page_url": f"/api/documents/{chunk.document_id}#page={chunk.page}",
        "audience": chunk.role,
        "label": f"{chunk.document_name} — PDF p. {chunk.page}",
    }


class Copilot:
    def __init__(self, retriever, generator=None):
        self.retriever = retriever
        self.generator = generator or GroqGenerator()

    def answer(self, question):
        hits = self.retriever.search(question)
        base = {
            "disclaimer": DISCLAIMER, "safety_note": safety_note(question, hits[:3]),
            "scope_note": (
                "Historical general guidance, not a model-specific service manual. "
                "PDF pages are counted from 1, including the cover. "
                "Professional-audience passages are not DIY instructions."
            ),
        }
        if not is_confident(hits) or unsupported_specificity(question, hits):
            return {**base, "mode": "not_found", "message": FALLBACK,
                    "answer": [], "sources": []}
        semantic_min, rerank_min = thresholds()
        evidence = [h for h in hits if h.semantic >= semantic_min and h.rerank >= rerank_min][:3]
        if not evidence:
            return {**base, "mode": "not_found", "message": FALLBACK,
                    "answer": [], "sources": []}

        excerpts = []
        selection_source = "extractive"
        generation_error = None
        try:
            excerpts = self.generator.select(question, evidence)
            selection_source = "groq"
        except GenerationUnavailable as exc:
            generation_error = str(exc)
            excerpts = []

        if not excerpts:
            excerpts = extractive_select(question, evidence)
            selection_source = "extractive"

        if not excerpts:
            return {**base, "mode": "not_found", "message": FALLBACK,
                    "answer": [], "sources": [],
                    **({"generation_error": generation_error} if generation_error else {})}

        sources = [citation(chunk, quote) for chunk, quote in excerpts]
        if selection_source == "groq":
            message = "Verified excerpts selected by Groq from the indexed documents."
        else:
            message = (
                "Answer built from exact sentences in the retrieved documents"
                + (
                    " (Groq unavailable or returned unverifiable quotes)."
                    if generation_error else
                    "."
                )
            )
        payload = {
            **base,
            "mode": "grounded",
            "message": message,
            "answer": sources,
            "sources": sources,
            "selection_source": selection_source,
        }
        if generation_error:
            payload["generation_error"] = generation_error
        return payload

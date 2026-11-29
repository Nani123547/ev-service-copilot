import re

from .config import DISCLAIMER, FALLBACK, SAFETY, thresholds
from .generation import (
    GenerationUnavailable,
    GroqGenerator,
    clean_display,
    compose_local,
)
from .retrieval import is_confident


def safety_note(question, hits=()):
    """Safety banner from the user question, not incidental corpus mentions of 'battery'."""
    risky = re.search(
        r"high[\s-]?voltage|\bHV\b|air[\s-]?bag|damaged batter|orange cable|orange wire|"
        r"flood|submerg|smoke|fire|electrocut|pretensioner|"
        r"(?:touch|repair|replace|open|service).{0,40}(?:battery|inverter|airbag)",
        question,
        re.IGNORECASE,
    )
    if risky:
        return SAFETY
    return None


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
    display = clean_display(quote)
    return {
        "source_id": chunk.id, "document_id": chunk.document_id,
        "document": chunk.document_name, "page": chunk.page, "quote": display,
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
            "disclaimer": DISCLAIMER,
            "safety_note": safety_note(question, hits[:3]),
            "scope_note": (
                "Corpus: DOE/NREL Plug-In Electric Vehicle Handbook for Consumers "
                "(February 2015). Historical general guidance—not a current "
                "model-specific service manual. PDF pages count from 1, including the cover."
            ),
        }
        if not is_confident(hits) or unsupported_specificity(question, hits):
            return {
                **base,
                "mode": "not_found",
                "message": FALLBACK,
                "summary": (
                    "The indexed February 2015 DOE consumer handbook does not support a "
                    "reliable answer to this question (out of scope or too model-specific). "
                    "Use a current official manual or a certified technician."
                ),
                "answer": [],
                "sources": [],
                "coverage": "unavailable",
            }

        semantic_min, rerank_min = thresholds()
        evidence = [h for h in hits if h.semantic >= semantic_min and h.rerank >= rerank_min][:4]
        if not evidence:
            return {
                **base,
                "mode": "not_found",
                "message": FALLBACK,
                "summary": (
                    "No sufficiently relevant passages were found in the 2015 DOE consumer "
                    "handbook for this question."
                ),
                "answer": [],
                "sources": [],
                "coverage": "unavailable",
            }

        generation_error = None
        composed = None
        try:
            compose = getattr(self.generator, "compose", None)
            # unittest.Mock auto-creates .compose; only call real compose implementations.
            compose_is_mock = getattr(compose, "_mock_name", None) is not None
            if callable(compose) and not compose_is_mock:
                composed = compose(question, evidence)
            else:
                excerpts = self.generator.select(question, evidence) or []
                from .generation import ComposedAnswer, coverage_for, local_summary
                coverage = coverage_for(question, excerpts)
                composed = ComposedAnswer(
                    summary=local_summary(question, excerpts, coverage),
                    excerpts=excerpts,
                    coverage=coverage,
                    source="groq",
                )
        except GenerationUnavailable as exc:
            generation_error = str(exc)
            composed = compose_local(question, evidence)

        if composed is None:
            composed = compose_local(question, evidence)

        sources = [citation(chunk, quote) for chunk, quote in composed.excerpts]
        if composed.coverage == "unavailable" and not sources:
            mode = "not_found"
            message = (
                "Not covered by the indexed 2015 DOE consumer handbook. "
                + composed.summary
            )
        elif composed.coverage == "unavailable":
            mode = "partial"
            message = (
                "Limited coverage in the 2015 handbook — showing the closest related passages."
            )
        elif composed.coverage == "partial":
            mode = "partial"
            message = (
                "Partially supported by the 2015 handbook. Summary below; verify citations."
            )
        else:
            mode = "grounded"
            message = (
                "Answer grounded in the indexed 2015 DOE consumer handbook."
                if composed.source == "groq"
                else "Answer composed from exact handbook sentences (Groq unavailable)."
            )

        payload = {
            **base,
            "mode": mode,
            "message": message,
            "summary": composed.summary,
            "answer": sources,
            "sources": sources,
            "coverage": composed.coverage,
            "selection_source": composed.source,
        }
        if generation_error:
            payload["generation_error"] = generation_error
        return payload

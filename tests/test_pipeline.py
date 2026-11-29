import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from evcopilot.generation import (
    GenerationUnavailable,
    GroqGenerator,
    extractive_select,
    locate_quote,
    validate_selection,
)
from evcopilot.ingestion import Chunk, chunk_page
from evcopilot.retrieval import Hit, is_confident, reciprocal_rank_fusion, rerank_hits
from evcopilot.service import Copilot, citation, safety_note, unsupported_specificity

TEXT = "Electric vehicles require fewer fluid changes and have fewer moving parts."
SOURCE = {"id": "test", "name": "Test Manual", "url": "https://example.org/manual.pdf",
          "role": "Consumer"}


@pytest.fixture
def hit():
    return Hit(Chunk("a", "test", "Test Manual", 8, TEXT, SOURCE["url"], "Consumer"), 0.7, 5.0)


@pytest.fixture(autouse=True)
def controlled_environment(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("MIN_SEMANTIC_SCORE", "0.32")
    monkeypatch.setenv("MIN_RERANK_SCORE", "0.0")


def test_chunking_overlap_and_stable_identity():
    chunks = chunk_page("one two three four five six seven", SOURCE, 7, size=4, overlap=1)
    assert [c.text for c in chunks] == ["one two three four", "four five six seven"]
    assert all(c.page == 7 for c in chunks)
    assert chunks == chunk_page("one two three four five six seven", SOURCE, 7, 4, 1)
    assert chunks[0].id != chunk_page(chunks[0].text, SOURCE, 8, 4, 1)[0].id


@pytest.mark.parametrize("size,overlap", [(0, 0), (4, 4), (4, -1)])
def test_invalid_chunk_sizes(size, overlap):
    with pytest.raises(ValueError):
        chunk_page(TEXT, SOURCE, 1, size, overlap)


def test_empty_page():
    assert chunk_page(" \n ", SOURCE, 1) == []


def test_fusion_rewards_agreement_and_ignores_duplicate_rank_entries():
    assert reciprocal_rank_fusion([[0, 1], [1, 2]])[0] == 1
    assert reciprocal_rank_fusion([[0, 0, 1]]) == [0, 1]
    assert reciprocal_rank_fusion([]) == []


def test_reranking_reorders_fused_candidates(hit):
    second = Hit(replace(hit.chunk, id="b"), 0.5, 0)
    reranker = Mock()
    reranker.predict.return_value = np.array([-2.0, 7.0])
    ranked = rerank_hits("maintenance", [hit, second], reranker)
    assert [h.chunk.id for h in ranked] == ["b", "a"]
    assert ranked[0].rerank == 7.0


def test_bad_rerank_scores_rejected(hit):
    reranker = Mock()
    reranker.predict.return_value = np.array([np.nan])
    with pytest.raises(ValueError):
        rerank_hits("maintenance", [hit], reranker)


@pytest.mark.parametrize("semantic,rerank", [(0.1, 5), (0.8, -2), (float("nan"), 7)])
def test_confidence_requires_both_finite_scores(hit, semantic, rerank):
    assert not is_confident([Hit(hit.chunk, semantic, rerank)])


def test_low_confidence_never_calls_generator(hit):
    retriever = Mock()
    retriever.search.return_value = [Hit(hit.chunk, 0.1, -3)]
    generator = Mock()
    result = Copilot(retriever, generator).answer("What is missing?")
    assert result["mode"] == "not_found"
    assert result["sources"] == []
    generator.select.assert_not_called()


def test_missing_key_uses_extractive_grounded_answer(hit):
    retriever = Mock()
    retriever.search.return_value = [hit]
    result = Copilot(retriever).answer("Why less maintenance?")
    assert result["mode"] in {"grounded", "partial"}
    assert result["selection_source"] == "extractive"
    assert result["generation_error"] == "missing_key"
    assert result["summary"]
    assert result["answer"] and len(result["answer"][0]["quote"]) >= 25
    assert result["sources"][0]["page"] == 8


def test_valid_excerpt_and_citation(hit):
    selection = validate_selection(
        {"excerpts": [{"source_id": "a", "quote": TEXT}]}, [hit]
    )
    assert selection == [(hit.chunk, TEXT)]
    formatted = citation(hit.chunk, TEXT)
    assert formatted["page"] == 8
    assert formatted["label"] == "Test Manual — PDF p. 8"
    assert formatted["page_url"].endswith("#page=8")


@pytest.mark.parametrize("payload", [
    {"excerpts": [{"source_id": "invented", "quote": "You should replace the battery every month."}]},
    {"excerpts": [{"source_id": "a", "quote": "You should replace the battery every month."}]},
    {"excerpts": "invalid"}, [],
])
def test_unverified_excerpts_rejected(hit, payload):
    with pytest.raises(ValueError):
        validate_selection(payload, [hit])


def test_validate_accepts_extra_keys_and_wrong_id_if_quote_matches(hit):
    payload = {"excerpts": [{"source_id": "invented", "quote": TEXT, "note": "x"}]}
    assert validate_selection(payload, [hit]) == [(hit.chunk, TEXT)]


def test_validate_empty_excerpts_ok(hit):
    assert validate_selection({"excerpts": []}, [hit]) == []


def test_locate_quote_handles_pdf_hyphenation():
    passage = "But PEVs raise other ques - tions about charging at home."
    assert locate_quote(
        "But PEVs raise other questions about charging at home.", passage
    ) == passage


def test_extractive_select_picks_maintenance_sentence(hit):
    picks = extractive_select("Why less maintenance?", [hit])
    assert picks
    assert "fluid" in picks[0][1].lower() or "moving parts" in picks[0][1].lower()


@pytest.mark.parametrize("question", [
    "Can I touch orange high-voltage wires?", "How do I replace an airbag?",
    "My battery is damaged after a flood", "How do I repair the traction inverter?",
])
def test_safety_note_even_without_evidence(question):
    assert "certified technician" in safety_note(question)
    assert "official manual" in safety_note(question)


def test_safety_note_ignores_incidental_corpus_battery(hit):
    hit.chunk = replace(hit.chunk, text="The high-voltage battery is energized.")
    assert safety_note("How does cold weather affect range?", [hit]) is None


def test_safety_note_from_risky_question(hit):
    assert safety_note("Is it safe to service a damaged battery?", [hit])


def test_specific_repair_is_rejected_before_provider(hit):
    retriever, generator = Mock(), Mock()
    retriever.search.return_value = [hit]
    assert Copilot(retriever, generator).answer("What is Tesla inverter torque?")["mode"] == "not_found"
    generator.select.assert_not_called()


def test_groq_retries_rate_limit_then_validates(hit, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-not-a-real-key")
    calls, sleeps = [], []

    def handler(request):
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(429, headers={"retry-after": "0"})
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
            "excerpts": [{"source_id": "a", "quote": TEXT}],
        })}}]})

    generator = GroqGenerator(httpx.MockTransport(handler), sleep=sleeps.append)
    assert generator.select("Maintenance?", [hit]) == [(hit.chunk, TEXT)]
    assert len(calls) == 3 and len(sleeps) == 2


@pytest.mark.parametrize("status,calls_expected", [(401, 1), (404, 1), (429, 3), (503, 3)])
def test_groq_errors_bounded(hit, monkeypatch, status, calls_expected):
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-not-a-real-key")
    handler = Mock(return_value=httpx.Response(status))
    generator = GroqGenerator(httpx.MockTransport(handler), sleep=lambda _: None)
    with pytest.raises(GenerationUnavailable):
        generator.select("Maintenance?", [hit])
    assert handler.call_count == calls_expected


def test_invalid_provider_response_fails_closed(hit, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-not-a-real-key")
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"choices": []}))
    with pytest.raises(GenerationUnavailable):
        GroqGenerator(transport).select("Maintenance?", [hit])


def test_provider_failure_falls_back_to_extractive(hit):
    retriever, generator = Mock(), Mock()
    retriever.search.return_value = [hit]
    generator.select.side_effect = GenerationUnavailable("provider_error")
    result = Copilot(retriever, generator).answer("Why less maintenance?")
    assert result["mode"] in {"grounded", "partial"}
    assert result["selection_source"] == "extractive"
    assert result["generation_error"] == "provider_error"
    assert result["summary"]
    assert result["answer"] and len(result["answer"][0]["quote"]) >= 25


def test_missing_key_message_is_explicit(hit):
    retriever, generator = Mock(), Mock()
    retriever.search.return_value = [hit]
    generator.select.side_effect = GenerationUnavailable("missing_key")
    result = Copilot(retriever, generator).answer("Why less maintenance?")
    assert result["mode"] in {"grounded", "partial"}
    assert result["selection_source"] == "extractive"
    assert result["generation_error"] == "missing_key"
    assert result["summary"]


def test_empty_groq_content_is_empty_response(hit, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-not-a-real-key")
    transport = httpx.MockTransport(lambda _: httpx.Response(
        200,
        json={
            "choices": [{
                "finish_reason": "length",
                "message": {"content": ""},
            }],
        },
    ))
    with pytest.raises(GenerationUnavailable, match="empty_response"):
        GroqGenerator(transport).select("Maintenance?", [hit])


def test_provider_can_abstain_falls_back_extractive(hit):
    retriever, generator = Mock(), Mock()
    retriever.search.return_value = [hit]
    generator.select.return_value = []
    result = Copilot(retriever, generator).answer("Why less maintenance?")
    assert result["mode"] in {"grounded", "partial", "not_found"}
    assert result["summary"]


def test_grounded_response(hit):
    retriever, generator = Mock(), Mock()
    retriever.search.return_value = [hit]
    generator.select.return_value = [(hit.chunk, TEXT)]
    answer = Copilot(retriever, generator).answer("Why less maintenance?")
    assert answer["mode"] in {"grounded", "partial"}
    assert answer["summary"]
    assert answer["answer"][0]["quote"] == TEXT


def test_api_ui_and_validation(monkeypatch, hit):
    from evcopilot.api import app

    copilot = Mock()
    copilot.answer.return_value = {"mode": "not_found"}
    copilot.retriever = SimpleNamespace(chunks=[hit.chunk], manifest={"sources": []})
    monkeypatch.setattr(app.state, "copilot", copilot, raising=False)
    # No context manager: inject a fake service without loading neural models.
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/style.css").status_code == 200
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["groq_key_configured"] is False
    assert client.get("/api/library").json() == {"sources": []}
    assert client.post("/api/ask", json={"question": "Test question?"}).status_code == 200
    assert client.post("/api/ask", json={"question": " " * 10}).status_code == 422
    assert client.post("/api/ask", json={"question": "a" * 601}).status_code == 422
    assert client.get("/api/documents/unknown").status_code == 404


def test_not_ready_returns_503(monkeypatch):
    from evcopilot.api import app

    monkeypatch.setattr(app.state, "copilot", None, raising=False)
    client = TestClient(app)
    assert client.get("/api/health").status_code == 503
    assert client.post("/api/ask", json={"question": "Maintenance?"}).status_code == 503


def test_empty_results_and_specificity():
    assert not is_confident([])
    assert unsupported_specificity("What does code P0AA6 mean?", [])


def test_weather_and_electric_current_are_not_automatically_out_of_scope():
    assert not unsupported_specificity("How does cold weather affect range?", [])
    assert not unsupported_specificity("What is direct current charging?", [])


def test_provider_network_errors_are_bounded(hit, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-not-a-real-key")
    handler = Mock(side_effect=httpx.ConnectError("offline"))
    with pytest.raises(GenerationUnavailable):
        GroqGenerator(httpx.MockTransport(handler), sleep=lambda _: None).select("Care?", [hit])
    assert handler.call_count == 3


def test_api_busy_returns_retryable_error(monkeypatch):
    from evcopilot.api import app, inference_lock

    monkeypatch.setattr(app.state, "copilot", Mock(), raising=False)
    inference_lock.acquire()
    try:
        response = TestClient(app).post("/api/ask", json={"question": "Maintenance?"})
        assert response.status_code == 429
    finally:
        inference_lock.release()

def test_lean_retrieval_flag(monkeypatch):
    from evcopilot import retrieval as R
    monkeypatch.delenv("LEAN_RETRIEVAL", raising=False)
    assert R.lean_retrieval_enabled() is False
    monkeypatch.setenv("LEAN_RETRIEVAL", "1")
    assert R.lean_retrieval_enabled() is True


def test_groq_compose_returns_summary(hit, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-not-a-real-key")
    body = {
        "summary": "Electric vehicles need less maintenance because they have fewer fluids and moving parts.",
        "coverage": "supported",
        "excerpts": [{"source_id": "a", "quote": TEXT}],
    }
    transport = httpx.MockTransport(lambda _: httpx.Response(
        200, json={"choices": [{"message": {"content": json.dumps(body)}}]},
    ))
    composed = GroqGenerator(transport).compose("Why less maintenance?", [hit])
    assert composed.source == "groq"
    assert composed.excerpts == [(hit.chunk, TEXT)]
    assert "maintenance" in composed.summary.lower()

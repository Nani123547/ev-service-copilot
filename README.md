---
title: EV Service Manual Copilot
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
license: mit
---

# EV Service Manual Copilot

**An evidence-first EV reference assistant—not a repair oracle.**

Built by **Koteswararao Kanaparthi**, Software Engineer · ML, data and cloud systems.
GitHub: [Nani123547/ev-service-copilot](https://github.com/Nani123547/ev-service-copilot).

Search public EV documents using BM25 and local semantic embeddings, fuse the rankings,
re-rank with a cross-encoder, and return page-cited evidence. Unsupported questions get an
explicit “not found” response **before any Groq call**.

> Informational only. Always follow the official manual and a certified technician.

## What it demonstrates

- End-to-end ingestion: download → PDF pages → overlapping chunks → local embeddings → saved index.
- BM25 + normalized cosine search → reciprocal-rank fusion → MiniLM cross-encoder.
- A confidence gate using both cosine similarity and cross-encoder relevance, plus conservative
  scope checks for model-specific repairs, fault codes and time-sensitive requests.
- Groq-assisted **extractive answer composition**: the model selects excerpts; every quote
  must appear verbatim in its cited retrieved passage. Invented citations or altered quotes
  are rejected. This is intentionally not unrestricted plain-language paraphrasing.
- Missing credentials, provider errors, rate limits or invalid output lead to cited
  **retrieval-only mode**, never an invented generated answer.
- Deterministic safety notes for high voltage, airbags and battery risks, including refusals.
- Responsive browser interface with examples, loading state, expandable sources, and PDF-page links.
- Small, inspectable evaluation dataset and offline unit tests. No cloud account needed to try it.

## Current corpus and honest scope

The default corpus is the **DOE/NREL Plug-In Electric Vehicle Handbook for Consumers,
February 2015**, publication DOE/GO-102015-4616: **16 PDF pages, 64 chunks**.
It covers general maintenance, range, charging and EVSE care. Its figures and standards are
historical—not current prices, connector compatibility, tax law, diagnostic instructions,
or model-specific service specifications.

NHTSA safety PDFs are optional: their server returned **HTTP 403** from this development
environment. They were **not indexed** and are not counted in the reported results.
An optional NHTSA recall API snapshot downloader was exercised successfully; it is not part
of the default evaluated index. No manufacturer owner's manual has been added without a
redistribution review. See [DATA_SOURCES.md](DATA_SOURCES.md).

## Measured quality

Measured locally on **2026-11-25** with real embeddings and the actual cross-encoder.
Dataset: **20 authored questions**, including 14 with inspected expected PDF pages and 6
out-of-scope questions.

- **Top-1 source-page hit-rate: 78.6% (11/14).**
- **Top-5 source-page hit-rate: 100% (14/14).**
- **Out-of-scope pre-LLM fallback: 100% (6/6).**
- **In-scope false fallback: 7.1% (1/14).**

Results and per-question scores: [`eval/results.json`](eval/results.json).
Separate six-question calibration examples and their initial conservative results are in
`eval/calibration.json` and `eval/calibration-results.json`.

These are **development/regression measurements, not a blind benchmark**. The evaluation
surfaced a scope-filter bug that was fixed before the final run. Page hits are measured
before the confidence gate, over distinct pages; they do not prove the returned chunk
contains a complete answer. The remaining false fallback concerns routine home-charger care.
The corpus and negative sample are small. No generated-answer quality score, zero-hallucination
rate, production safety certification, deployment latency, or live Groq test is claimed.

## Run locally · Windows PowerShell

Python 3.11+ is required; validated with Python 3.12.10. From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/build_index.py
.\.venv\Scripts\python.exe -m uvicorn evcopilot.api:app --host 127.0.0.1 --port 7860
```

Open **http://localhost:7860**. First-time setup downloads the two small model checkpoints;
normal server startup loads the pre-built index and checkpoints, not the PDFs.
No key is required for retrieval-only mode.

On Linux/macOS, use `python3 -m venv .venv` and `.venv/bin/python` instead.

### Enable Groq

Get a free key at **https://console.groq.com/keys**. Keep it private.
Set `GROQ_API_KEY` through your environment or secret manager before starting Uvicorn.
`.env.example` documents the variables; `.env` is ignored by Git and Docker.
The application **does not automatically load `.env` files**. If you use one through your
shell or an environment loader, only export it locally and never print its contents.

Default `GROQ_MODEL`: **`openai/gpt-oss-20b`**. Verified on 2026-11-25 against Groq's
[current models](https://console.groq.com/docs/models),
[free-tier limits](https://console.groq.com/docs/rate-limits) and
[deprecations](https://console.groq.com/docs/deprecations).
The older `llama-3.1-8b-instant` default is no longer available on the free tier.
Model access and quotas can change; override `GROQ_MODEL` if necessary.

For gpt-oss, the client sets `reasoning_format=hidden`, `reasoning_effort=low` (override with
`GROQ_REASONING_EFFORT`), and `max_completion_tokens` default **4096** (`GROQ_MAX_TOKENS`).
Reasoning tokens share that budget; a low cap yields empty content and retrieval-only mode.
Excerpt selection prefers Groq **JSON object** mode (with request fallbacks), then local
verbatim quote checks (tolerant of PDF hyphenation). Groq is asked for a **grounded summary** plus verified quotes. If Groq fails, local extractive sentences still produce a user-facing `summary` with citations. When the 2015 handbook cannot answer, coverage is marked unavailable/partial and the UI says so.

The HTTP client makes at most three attempts on 408/429/5xx and transport failures,
with bounded exponential backoff, jitter for HTTP retries, and capped `Retry-After`.
Non-transient errors are not retried. Missing/invalid credentials, empty model output,
unavailable Groq and unverifiable output remain usable as retrieval-only results with an
explicit `generation_error` code in the JSON. Only the question and qualifying passages are
sent to Groq; do not submit private information. Questions are not persisted by the application.

### Rebuild and evaluate

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe scripts/evaluate.py
```

Tests use mocks for Groq and neural inference; they require no keys or model downloads.
Evaluation requires the real pre-built index and models but **never calls Groq**.
The final regression suite passed **46 tests**, Ruff passed, and browser JavaScript passed
`node --check`. A real-model Microsoft Edge smoke test passed retrieval-only results,
source expansion, the page-8 PDF, safe fallback and a 390px mobile layout without JS errors.
To repeat it with Microsoft Edge installed, install `.[browser]` and run
`python scripts/smoke_ui.py`; it uses no Groq key, starts a temporary loopback server,
saves screenshots under ignored `_local/screenshots/`, then shuts the server down.
Defaults: `MIN_SEMANTIC_SCORE=0.32`, `MIN_RERANK_SCORE=0.0`, `MODEL_THREADS=2`.
Re-ranker scores are raw relevance logits, **not probabilities**. Threshold changes require
re-evaluation. Rebuilding with new documents also changes the scope of the measurements.

### Optional NHTSA sources

```powershell
.\.venv\Scripts\python.exe scripts/download_data.py --with-recalls
.\.venv\Scripts\python.exe scripts/build_index.py
```

This includes a snapshot of 2020 Chevrolet Bolt EV recalls, rendered as a clearly labelled
**generated PDF**, not an official paginated notice. It is not live or VIN-specific.
The downloader can also attempt `--with-nhtsa`; HTTP access restrictions must be resolved
with the publisher, not bypassed. Each downloader run selects a fresh manifest; run without
flags and rebuild to restore the evaluated default corpus.

## API and layout

- `POST /api/ask` with `{"question":"Why do EVs need less maintenance?"}`.
- `GET /api/health` returns 200 when ready (includes `retrieval_mode` and `groq_key_configured`), otherwise 503.
- `GET /api/library` exposes the actual indexed sources and provenance.
- `GET /api/documents/{document_id}` serves an allowlisted local PDF for page inspection.
- `/docs` provides FastAPI's interactive API schema.

`evcopilot/` holds ingestion, retrieval, provider validation, orchestration and API code.
`scripts/` builds data and reports. `web/` is the no-build browser UI. `tests/` is the
offline regression suite. `data/`, `artifacts/`, model caches and `_local/` are ignored.
The requested private decision and evaluation notes are in `_local/docs/`.

## Hosting

See [DEPLOYMENT.md](DEPLOYMENT.md). **Free path: Render Docker** (`render.yaml`, plan Free).
Free instances are 512 MB, so production free deploys set `LEAN_RETRIEVAL=1` (BM25-only).
Full hybrid MiniLM retrieval needs ~2 GB RAM (local or paid). HF Docker Spaces need PRO.
The image build still prepares the public corpus/index; no index is committed to Git.

## Limitations and next steps

- Exact quotes establish literal provenance—not relevance, completeness or safe applicability.
  The excerpt validator does not prove sentence boundaries or preserve all surrounding context.
- The small 2015 consumer corpus is a demonstrator, not a modern EV service knowledge base.
- Word-window chunks can split sentences; PDF columns and hyphenation can degrade readability.
  Scanned-only PDFs require an OCR stage not implemented here.
- Safety-term and vehicle-specific guards are conservative heuristics, not exhaustive classifiers.
- A single-process inference lock protects free CPU resources; it is not per-user rate limiting,
  distributed coordination, or an abuse-prevention gateway.
- Checkpoint revisions and dependency patch versions are not fully locked; source/index hashes
  and installed evaluation versions are recorded, but byte-identical rebuilds are not promised.
- Add rights-reviewed current manuals, larger held-out/adversarial evaluation, sentence-aware
  extraction, and a semantic faithfulness review before considering freer paraphrasing.

Code is MIT licensed. Documents, excerpts and model weights retain their own terms.

# Deployment (free-first)

Primary free host: **[Render](https://render.com) Docker web service**.
Hugging Face **Docker/Gradio Spaces require a paid plan**; free HF is Static-only and cannot run this API.

## Why Render free uses lean retrieval

| Plan | RAM | Runtime mode |
|------|-----|----------------|
| Render **Free** | 512 MB | `LEAN_RETRIEVAL=1` → **BM25-only** (no Torch models in RAM) |
| Local / paid ≥ **2 GB** | 2 GB+ | Full **hybrid** BM25 + MiniLM + cross-encoder (default) |

The Docker **build** still downloads public PDFs, builds the vector index, and may cache MiniLM weights so the image is self-contained. Free **runtime** skips loading those neural models so the process fits in 512 MB. Quality is lower than the measured hybrid eval in the README; the UI, citations, Groq grounding, and safety gates still work.

Free Render limits (as of platform docs): spins down after ~15 minutes idle (~1 minute wake), 750 free instance hours/month, shared build minutes/bandwidth. Do not use free tier as production SLA.

## Deploy on Render (recommended)

### A. Blueprint (repo already has `render.yaml`)

1. Sign up at https://dashboard.render.com (Hobby workspace is free; no card required for Free compute).
2. **New → Blueprint** → connect **GitHub** → select `Nani123547/ev-service-copilot`.
3. Apply the Blueprint. Confirm plan **Free**.
4. Open the service → **Environment**:
   - `LEAN_RETRIEVAL=1` (set by Blueprint)
   - **Required for verified excerpts:** secret **`GROQ_API_KEY`** from https://console.groq.com/keys
     (Dashboard → Environment → Add `GROQ_API_KEY` → mark secret → Save). Without it the site
     still searches documents but stays in **RETRIEVAL ONLY** mode.
   - Optional `GROQ_MODEL=openai/gpt-oss-20b`
   - Optional `GROQ_MAX_TOKENS=4096` and `GROQ_REASONING_EFFORT=low` (defaults in app code;
     needed so gpt-oss reasoning does not exhaust the completion budget and return empty JSON)
5. Wait for the first Docker build (CPU Torch + index; can take **10–20+ minutes**). Watch Logs.
6. Open the service URL → `/api/health` should return ready JSON with `retrieval_mode` and
   `groq_key_configured` (`true` only after the secret is set and the service has restarted).
7. UI is at `/`. API docs at `/docs`.

### B. Manual Web Service

1. **New → Web Service** → same GitHub repo, branch `main`.
2. Language/runtime: **Docker** (Dockerfile path `.`).
3. Instance type: **Free**.
4. Health check path: `/api/health`.
5. Environment variables as above.
6. Deploy.

Auto-deploys run on each push to `main`.

## Optional: full hybrid on paid Render

Unset `LEAN_RETRIEVAL` (or set `0`) and use at least **1 CPU / 2 GB** (`1c-2g`). That matches local measured retrieval. Free 512 MB is not enough for reliable Torch + two MiniLM loads.

## Groq secret

- Free key: https://console.groq.com/keys
- Store only as a **secret** env var named `GROQ_API_KEY`.
- Never commit `.env`, put the key in the Dockerfile, or paste it into the README.
- Without the key, **retrieval-only** mode still returns cited passages.

## Verify after deploy

- `GET /api/health` → `status: ready`, `retrieval_mode: bm25_lean` on free, and
  `groq_key_configured: true` when the secret is present
- Ask: “Why do all-electric vehicles require less maintenance?”
- Without Groq key: **RETRIEVAL ONLY** / passages and message about missing key
- With Groq key: **VERIFIED EXCERPTS** (`mode: grounded`) when evidence passes checks
- If key is set but answers stay retrieval-only, check the JSON field `generation_error`
  (`invalid_key`, `empty_response`, `provider_error`, …) and Render logs
- Out-of-scope torque/model question → **NOT FOUND** + safety note when applicable
- First request after idle may wait while the free instance wakes

### Common free-host failure: empty or rejected Groq JSON

`openai/gpt-oss-20b` is a **reasoning** model. Completion tokens are shared with hidden
reasoning. If `max_completion_tokens` is too low, Groq can return HTTP 200 with empty
`message.content`. This app sets `reasoning_format=hidden`, `reasoning_effort=low`, and a
4096-token default budget. Excerpt selection prefers **JSON object** mode (with fallbacks),
then verifies quotes locally (including PDF hyphenation tolerance). If Groq still fails or
returns unverifiable quotes, the service returns a **summary** grounded in handbook passages (Groq when available,
otherwise local extractive sentences). If the old 2015 corpus cannot support the question,
the UI says so explicitly while still showing the closest evidence.

## Local Docker

```sh
docker build -t ev-copilot .
docker run --rm -p 7860:7860 -e LEAN_RETRIEVAL=1 ev-copilot
# full hybrid (needs enough host RAM):
docker run --rm -p 7860:7860 --env-file .env ev-copilot
```

`PORT` defaults to `7860`; Render injects its own `PORT`.

## Hugging Face

- **Static** Space: landing page only (not this FastAPI app).
- **Docker** Space: requires HF **PRO** (or paid compute). If you have PRO, use this repo’s Dockerfile, `app_port: 7860`, and set `GROQ_API_KEY` as a Space secret. Prefer **without** `LEAN_RETRIEVAL` on ≥2 GB hardware.

## Operations notes

- Index and PDFs are **inside the image**; no disk volume required.
- One Uvicorn worker; in-process lock returns HTTP 429 when busy.
- Free builds can exhaust monthly **build minutes** if you redeploy often; push less while iterating on docs-only changes if needed.
- No production abuse gateway, multi-tenant quotas, or uptime SLA on free hosts.

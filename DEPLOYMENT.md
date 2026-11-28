# Deploy to Hugging Face Spaces

## Create the Space

1. Create a free account at https://huggingface.co and choose **Create new Space**.
2. Select the **Docker** SDK and free/basic CPU hardware. This repository's README declares
   `sdk: docker` and `app_port: 7860`.
3. Upload/push the project code, `sources.json`, `Dockerfile`, README and browser assets.
   Do **not** upload `.env`, `.venv`, `_local`, downloaded PDFs, extracted text or the local index.
4. Let the image build. It installs CPU PyTorch and dependencies, downloads the default DOE
   source, caches both MiniLM checkpoints, and **builds the vector index at image-build time**.
   This first build requires network access and can take several minutes. NHTSA PDF endpoints
   are not required by the default build.
5. The container starts Uvicorn on `0.0.0.0:7860` as user 1000. It loads pre-built artifacts;
   it does not re-ingest the corpus on each wake-up.

If the build cannot download a required public source, fail the build rather than shipping
an empty index. Recheck publisher access or use a permission-reviewed private artifact;
do not disable certificate validation, scrape through a restriction, or embed access tokens.
Review [DATA_SOURCES.md](DATA_SOURCES.md) before adding any new documents.

## Add Groq as a Space secret

1. Obtain a free API key at **https://console.groq.com/keys** (sign up at console.groq.com).
2. Open your Space → **Settings** → **Variables and secrets** → add a **Secret**.
3. Name it **`GROQ_API_KEY`** and paste the key into the secret-value field.
4. Optionally add a public variable **`GROQ_MODEL=openai/gpt-oss-20b`**.
5. Restart the Space if required. Never paste the key into source code, README, a Docker
   build argument, a public variable, a screenshot, or a Git commit.

The secret is injected as an environment variable at runtime. The Dockerfile does not
need it at build time. Without it, retrieval-only mode remains functional.
The model was verified on 2026-11-25; recheck https://console.groq.com/docs/models and
https://console.groq.com/docs/rate-limits if your organization cannot access it.

## Verify

- `/api/health` should return `{"status":"ready"}`.
- Ask “Why do all-electric vehicles require less maintenance?” and expand a citation.
- Open the PDF-page link and confirm the quote on physical PDF page 8.
- Without a Groq key, confirm **RETRIEVAL ONLY**, passages, and no composed answer.
- With a valid key, confirm **VERIFIED EXCERPTS** and verbatim evidence; if the output
  fails verification, retrieval-only fallback is expected, not an application failure.
- Ask “What is the exact inverter bolt torque for a 2025 Tesla Model 3?” and confirm
  **NOT FOUND** with a certified-technician safety note.
- During 429/5xx or network failures, retries are bounded and passages remain available.
  The tests simulate these failures without spending quota.

## Local Docker alternative

```sh
docker build -t ev-copilot .
docker run --rm -p 7860:7860 ev-copilot
```

For a local private `.env` file, `docker run --rm --env-file .env -p 7860:7860 ev-copilot`
passes variables at runtime; `.dockerignore` keeps the file out of the image build context.

## Operations and limitations

- Source/index files live in the image. A restart does not require persistent storage.
- Both model caches are included. `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` prevent
  runtime model downloads, not Groq calls.
- Use one Uvicorn worker. The process-level inference lock prevents concurrent CPU-heavy
  requests in this demonstration; a busy response is HTTP 429 with a friendly message.
- Free Spaces may sleep. Index pre-building avoids re-embedding, not container/model cold starts.
- No startup-time, public URL or deployed-performance claim has been measured yet.
- Docker build was not run in this development environment because the Docker engine was
  unavailable. Python tests, actual ingestion/indexing and evaluation ran locally.
- For production, add an abuse-prevention gateway, request budgets, maintained documents,
  telemetry without sensitive query logging, and substantially broader evaluation.

Reference: https://huggingface.co/docs/hub/spaces-sdks-docker.

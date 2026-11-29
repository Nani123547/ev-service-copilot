FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    MODEL_THREADS=2 \
    TOKENIZERS_PARALLELISM=false

RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app
COPY pyproject.toml ./
COPY evcopilot ./evcopilot
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install .
COPY --chown=user:user scripts ./scripts
COPY --chown=user:user sources.json ./
COPY --chown=user:user web ./web
RUN chown user:user /home/user/app
USER user

# Public sources only; no API key is needed or exposed during the build.
# The index and both model checkpoints are baked into the image, not rebuilt at startup.
RUN python scripts/download_data.py && python scripts/build_index.py
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EXPOSE 7860
# Render/Fly inject PORT; Hugging Face Spaces default remains 7860.
CMD ["sh", "-c", "uvicorn evcopilot.api:app --host 0.0.0.0 --port ${PORT:-7860}"]

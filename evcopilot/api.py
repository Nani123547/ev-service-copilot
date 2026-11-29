import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import DATA, ROOT
from .retrieval import Retriever
from .service import Copilot


@asynccontextmanager
async def lifespan(app):
    try:
        app.state.copilot = Copilot(Retriever())
    except (OSError, ValueError, KeyError, RuntimeError):
        app.state.copilot = None
    yield


app = FastAPI(title="EV Service Manual Copilot", lifespan=lifespan)
inference_lock = threading.Lock()


class Question(BaseModel):
    question: str = Field(min_length=4, max_length=600, pattern=r"\S")


@app.get("/api/health")
def health():
    import os

    copilot = getattr(app.state, "copilot", None)
    if copilot is None:
        raise HTTPException(503, "Index or models unavailable. Run download_data and build_index.")
    mode = copilot.retriever.manifest.get("retrieval_mode", "hybrid")
    return {
        "status": "ready",
        "retrieval_mode": mode,
        "groq_key_configured": bool(os.environ.get("GROQ_API_KEY")),
    }


@app.post("/api/ask")
def ask(body: Question):
    copilot = getattr(app.state, "copilot", None)
    if copilot is None:
        raise HTTPException(503, "The document index is unavailable. Please try again later.")
    if not inference_lock.acquire(blocking=False):
        raise HTTPException(429, "The CPU is handling another question. Please try again shortly.")
    try:
        return copilot.answer(body.question.strip())
    finally:
        inference_lock.release()


@app.get("/api/library")
def library():
    copilot = getattr(app.state, "copilot", None)
    if copilot is None:
        raise HTTPException(503, "Index unavailable")
    return copilot.retriever.manifest


@app.get("/api/documents/{document_id}")
def document(document_id: str):
    copilot = getattr(app.state, "copilot", None)
    ids = {c.document_id for c in copilot.retriever.chunks} if copilot else set()
    if document_id not in ids:
        raise HTTPException(404, "Document not indexed")
    return FileResponse(DATA / f"{document_id}.pdf", media_type="application/pdf")


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")

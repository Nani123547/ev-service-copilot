import hashlib
import json
import os
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .config import EMBED_MODEL, INDEX, RERANK_MODEL, thresholds
from .ingestion import Chunk


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def lean_retrieval_enabled():
    # Free hosts (e.g. Render 512 MB) cannot reliably load Torch + MiniLM pair.
    return os.getenv("LEAN_RETRIEVAL", "").strip().lower() in {"1", "true", "yes", "on"}


def load_models():
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    torch.set_num_threads(int(os.getenv("MODEL_THREADS", "2")))
    return (
        SentenceTransformer(EMBED_MODEL, device="cpu"),
        CrossEncoder(RERANK_MODEL, device="cpu", max_length=384),
    )


def reciprocal_rank_fusion(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(dict.fromkeys(ranking), 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


@dataclass
class Hit:
    chunk: Chunk
    semantic: float
    rerank: float


def rerank_hits(query, candidates, reranker):
    if not candidates:
        return []
    scores = np.asarray(reranker.predict(
        [(query, hit.chunk.text) for hit in candidates], batch_size=16,
        show_progress_bar=False,
    )).reshape(-1)
    if len(scores) != len(candidates) or not np.isfinite(scores).all():
        raise ValueError("Invalid reranker scores")
    return sorted(
        [Hit(hit.chunk, hit.semantic, float(score)) for hit, score in zip(candidates, scores)],
        key=lambda hit: (-hit.rerank, hit.chunk.id),
    )


def is_confident(hits):
    semantic_min, rerank_min = thresholds()
    return bool(hits and any(
        np.isfinite(hit.semantic) and np.isfinite(hit.rerank)
        and hit.semantic >= semantic_min and hit.rerank >= rerank_min
        for hit in hits[:3]
    ))


class Retriever:
    def __init__(self, path=INDEX):
        metadata = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if metadata["embedding_model"] != EMBED_MODEL:
            raise ValueError("Embedding model mismatch; rebuild the index")
        for name, expected in metadata["files"].items():
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
                raise ValueError("Index integrity check failed; rebuild the index")
        self.chunks = [
            Chunk(**row) for row in json.loads((path / "chunks.json").read_text(encoding="utf-8"))
        ]
        self.vectors = np.load(path / "embeddings.npy", allow_pickle=False)
        if len(self.chunks) != len(self.vectors) or not self.chunks:
            raise ValueError("Empty or inconsistent index")
        self.bm25 = BM25Okapi([tokenize(chunk.text) for chunk in self.chunks])
        self.lean = lean_retrieval_enabled()
        self.encoder = self.reranker = None
        if not self.lean:
            self.encoder, self.reranker = load_models()
        self.manifest = {**metadata, "retrieval_mode": "bm25_lean" if self.lean else "hybrid"}

    def search(self, question, top_k=5):
        keyword = np.asarray(self.bm25.get_scores(tokenize(question)), dtype=float)
        if self.lean:
            peak = float(keyword.max()) if keyword.size else 0.0
            scale = peak if peak > 0 else 1.0
            order = [int(i) for i in np.argsort(-keyword)[:20] if keyword[i] > 0]
            ranked = [
                Hit(self.chunks[i], float(keyword[i] / scale), float(keyword[i] / scale))
                for i in order
            ]
        else:
            vector = self.encoder.encode([question], normalize_embeddings=True)[0]
            semantic = self.vectors @ vector
            dense_order = np.argsort(-semantic)[:20].tolist()
            sparse_order = [int(i) for i in np.argsort(-keyword)[:20] if keyword[i] > 0]
            merged = reciprocal_rank_fusion([dense_order, sparse_order])[:20]
            candidates = [Hit(self.chunks[i], float(semantic[i]), 0.0) for i in merged]
            ranked = rerank_hits(question, candidates, self.reranker)
        # Diversify overlapping windows so top-5 measures five distinct source pages.
        seen, result = set(), []
        for hit in ranked:
            key = (hit.chunk.document_id, hit.chunk.page)
            if key not in seen:
                result.append(hit)
                seen.add(key)
            if len(result) >= top_k:
                break
        return result

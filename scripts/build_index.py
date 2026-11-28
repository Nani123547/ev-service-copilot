import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from evcopilot.config import DATA, EMBED_MODEL, INDEX, RERANK_MODEL
from evcopilot.ingestion import extract_pdf
from evcopilot.retrieval import load_models


def main():
    sources = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    chunks = []
    for source in sources:
        path = DATA / f"{source['id']}.pdf"
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError("Source changed since download; refresh provenance")
        chunks.extend(extract_pdf(path, source))
    if not chunks:
        raise ValueError("No extractable text; OCR is not implemented")
    encoder, _ = load_models()
    vectors = encoder.encode(
        [row["text"] for row in chunks], normalize_embeddings=True,
        batch_size=32, show_progress_bar=True,
    )
    INDEX.mkdir(parents=True, exist_ok=True)
    (INDEX / "chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    np.save(INDEX / "embeddings.npy", vectors.astype(np.float32), allow_pickle=False)
    manifest = {
        "embedding_model": EMBED_MODEL, "reranker_model": RERANK_MODEL,
        "chunk_words": 160, "overlap_words": 35, "chunks": len(chunks),
        "sources": sources,
        "files": {name: hashlib.sha256((INDEX / name).read_bytes()).hexdigest()
                  for name in ("chunks.json", "embeddings.npy")},
    }
    (INDEX / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Built {len(chunks)} chunks from {len(sources)} documents in {INDEX}")


if __name__ == "__main__":
    main()

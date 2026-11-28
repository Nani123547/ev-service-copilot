import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INDEX = ROOT / "artifacts" / "index"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DISCLAIMER = "Informational only. Always follow the official manual and a certified technician."
FALLBACK = (
    "I couldn't find a sufficiently supported answer in the indexed documents. "
    "Please consult the official manual or a certified technician. I won't guess."
)
SAFETY = (
    "Safety: High-voltage components, airbags, and damaged batteries require a certified "
    "technician. Always follow the official manual; do not attempt these repairs yourself. "
    "For smoke, fire, or immediate danger, move away and contact emergency services."
)


def thresholds():
    return (
        float(os.getenv("MIN_SEMANTIC_SCORE", "0.32")),
        float(os.getenv("MIN_RERANK_SCORE", "0.0")),
    )

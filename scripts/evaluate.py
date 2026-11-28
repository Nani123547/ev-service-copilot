"""Measure source-page retrieval and the pre-LLM gate; never calls Groq."""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evcopilot.config import INDEX, ROOT, thresholds
from evcopilot.retrieval import Retriever, is_confident
from evcopilot.service import unsupported_specificity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval/questions.json")
    parser.add_argument("--output", default="eval/results.json")
    args = parser.parse_args()
    dataset = ROOT / args.dataset
    rows = json.loads(dataset.read_text(encoding="utf-8"))
    retriever = Retriever()
    details = []
    for row in rows:
        start = time.perf_counter()
        hits = retriever.search(row["question"])
        retrieved = [[hit.chunk.document_id, hit.chunk.page] for hit in hits]
        abstain = not is_confident(hits) or unsupported_specificity(row["question"], hits)
        details.append({
            **row, "retrieved": retrieved,
            "top1": any(pair in row["expected"] for pair in retrieved[:1]),
            "top5": any(pair in row["expected"] for pair in retrieved[:5]),
            "abstained": bool(abstain),
            "scores": [{"semantic": round(h.semantic, 5), "rerank": round(h.rerank, 5)}
                       for h in hits],
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        })
    inside = [row for row in details if row["expected"]]
    outside = [row for row in details if not row["expected"]]
    metrics = {
        "in_scope": len(inside), "out_of_scope": len(outside),
        "top1_hits": sum(row["top1"] for row in inside),
        "top5_hits": sum(row["top5"] for row in inside),
        "top1_hit_rate": sum(row["top1"] for row in inside) / len(inside) if inside else None,
        "top5_hit_rate": sum(row["top5"] for row in inside) / len(inside) if inside else None,
        "out_of_scope_fallbacks": sum(row["abstained"] for row in outside),
        "out_of_scope_fallback_rate": (
            sum(row["abstained"] for row in outside) / len(outside) if outside else None
        ),
        "in_scope_false_fallbacks": sum(row["abstained"] for row in inside),
        "in_scope_false_fallback_rate": (
            sum(row["abstained"] for row in inside) / len(inside) if inside else None
        ),
    }
    report = {
        "measured_at": datetime.now(UTC).isoformat(),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "index_manifest_sha256": hashlib.sha256((INDEX / "manifest.json").read_bytes()).hexdigest(),
        "thresholds": dict(zip(("semantic", "rerank"), thresholds())),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("sentence-transformers", "numpy", "rank-bm25")},
        "scope": "Retrieval and pre-generation abstention only. No answer-quality or live Groq test.",
        "metrics": metrics, "details": details,
    }
    (ROOT / args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

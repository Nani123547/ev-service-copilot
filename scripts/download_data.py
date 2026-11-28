"""Fetch source PDFs without redistributing them in Git."""
import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx
from pypdf import PdfReader

from evcopilot.config import DATA, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-recalls", action="store_true")
    parser.add_argument("--with-nhtsa", action="store_true",
                        help="NHTSA PDF endpoints may deny automated access (403)")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    sources = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    records = []
    with httpx.Client(timeout=90, follow_redirects=True) as client:
        for source in sources:
            if source.get("optional") and not args.with_nhtsa:
                continue
            path = DATA / f"{source['id']}.pdf"
            if not path.exists():
                response = client.get(source["url"])
                response.raise_for_status()
                if not response.content.startswith(b"%PDF"):
                    raise ValueError(f"Not a PDF: {source['id']}")
                path.write_bytes(response.content)
            records.append({
                **source, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "pages": len(PdfReader(path).pages),
                "observed_at": datetime.now(UTC).isoformat(),
            })
            print(f"Ready: {source['id']} ({records[-1]['pages']} pages)")
        if args.with_recalls:
            records.append(download_recalls(client))
    (DATA / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def download_recalls(client):
    from html import escape

    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

    url = ("https://api.nhtsa.gov/recalls/recallsByVehicle"
           "?make=CHEVROLET&model=BOLT%20EV&modelYear=2020")
    response = client.get(url)
    response.raise_for_status()
    payload = response.json()
    (DATA / "recalls.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    path = DATA / "nhtsa-recalls.pdf"
    style = getSampleStyleSheet()
    flow = []
    for record in sorted(payload["results"], key=lambda row: row["NHTSACampaignNumber"]):
        if flow:
            flow.append(PageBreak())
        flow.append(Paragraph("NHTSA API snapshot — 2020 Chevrolet Bolt EV", style["Heading1"]))
        flow.append(Paragraph(
            "Generated PDF, not an official paginated notice. Historical snapshot; "
            "not VIN-specific. Check current recall status with NHTSA and your dealer.",
            style["Normal"],
        ))
        for field in ("NHTSACampaignNumber", "ReportReceivedDate", "Component",
                      "Summary", "Consequence", "Remedy"):
            flow.append(Paragraph(escape(f"{field}: {record.get(field, '')}"), style["Normal"]))
    SimpleDocTemplate(str(path)).build(flow)
    return {
        "id": "nhtsa-recalls", "name": "NHTSA Recall API — generated historical snapshot",
        "url": url, "role": "Historical recall records; not live or VIN-specific",
        "terms": "Public API; manufacturer-supplied fields, no redistribution assumed",
        "redistribute": False, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "pages": len(PdfReader(path).pages),
        "observed_at": datetime.now(UTC).isoformat(),
    }


if __name__ == "__main__":
    main()

import hashlib
import re
from dataclasses import asdict, dataclass

from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    document_name: str
    page: int
    text: str
    url: str
    role: str


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_page(text: str, source: dict, page: int, size=160, overlap=35) -> list[Chunk]:
    """Word windows never cross physical PDF page boundaries."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > overlap >= 0")
    words = normalize(text).split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        content = " ".join(words[start:start + size])
        identity = f"{source['id']}:{page}:{start}:{content}"
        chunks.append(Chunk(
            hashlib.sha256(identity.encode()).hexdigest()[:20], source["id"],
            source["name"], page, content, source["url"], source["role"],
        ))
        if start + size >= len(words):
            break
    return chunks


def extract_pdf(path, source):
    chunks = []
    for page, item in enumerate(PdfReader(path).pages, 1):
        chunks.extend(chunk_page(item.extract_text() or "", source, page))
    return [asdict(chunk) for chunk in chunks]

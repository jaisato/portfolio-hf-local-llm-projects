from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class DocumentChunk:
    document: str
    chunk_id: str
    text: str


def read_text_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8")
    raise ValueError(f"Formato no soportado: {path}")


def normalize_text(text: str) -> str:
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def chunk_text(text: str, *, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("chunk_size debe ser positivo y overlap estar entre 0 y chunk_size - 1")
    text = normalize_text(text)
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def load_documents(path: str | Path, *, chunk_size: int, overlap: int) -> list[DocumentChunk]:
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"No existe docs_path: {root}")

    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".md", ".txt", ".pdf"})
    chunks: list[DocumentChunk] = []
    for file_path in files:
        text = read_text_file(file_path)
        for idx, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap)):
            chunks.append(DocumentChunk(document=str(file_path), chunk_id=f"{file_path.name}:{idx}", text=chunk))
    return chunks

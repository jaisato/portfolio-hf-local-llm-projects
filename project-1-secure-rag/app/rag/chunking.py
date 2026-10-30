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


def resolve_within(path: str | Path, allowed_root: str | Path) -> Path:
    """Resuelve `path` y exige que quede dentro de `allowed_root` (symlinks incluidos)."""
    root = Path(allowed_root).resolve()
    candidate = Path(path)
    if not candidate.is_absolute():
        # Relativa al directorio de trabajo, como antes: `data/docs` sigue valiendo.
        candidate = Path.cwd() / candidate
    resolved = candidate.resolve()
    if resolved != root and root not in resolved.parents:
        raise PermissionError(f"docs_path fuera del directorio permitido ({root}): {path}")
    return resolved


def load_documents(
    path: str | Path,
    *,
    chunk_size: int,
    overlap: int,
    allowed_root: str | Path | None = None,
) -> list[DocumentChunk]:
    root = resolve_within(path, allowed_root) if allowed_root is not None else Path(path)
    if not root.exists():
        raise FileNotFoundError(f"No existe docs_path: {root}")

    if root.is_file():
        if root.suffix.lower() not in {".md", ".txt", ".pdf"}:
            # Un fichero suelto con formato no soportado devolvía [] en silencio (API 200
            # con chunks_indexed=0) mientras read_text_file rechaza ese mismo formato.
            raise ValueError(f"Formato no soportado: {root.name} (solo .md, .txt y .pdf)")
        files = [root]
    else:
        files = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
        )
    chunks: list[DocumentChunk] = []
    for file_path in files:
        if allowed_root is not None:
            # Un enlace simbólico dentro del directorio no debe sacar la lectura fuera.
            resolve_within(file_path, allowed_root)
        # Ruta relativa, no sólo el nombre: dos `README.md` en subcarpetas
        # distintas compartían chunk_id.
        relative = file_path.relative_to(root).as_posix() if file_path != root else file_path.name
        text = read_text_file(file_path)
        for idx, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap)):
            chunks.append(DocumentChunk(document=str(file_path), chunk_id=f"{relative}:{idx}", text=chunk))
    return chunks

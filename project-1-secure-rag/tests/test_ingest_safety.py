import os
import uuid

import pytest

from app.rag.chunking import DocumentChunk, load_documents
from app.rag.vector_store import QdrantVectorStore


def _write(path, text="contenido de prueba suficiente"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_path_outside_docs_root_is_rejected(tmp_path):
    root = tmp_path / "docs"
    _write(root / "a.md")
    _write(tmp_path / "secret" / "s.txt")
    with pytest.raises(PermissionError):
        load_documents(tmp_path / "secret", chunk_size=100, overlap=10, allowed_root=root)
    with pytest.raises(PermissionError):
        load_documents(root / ".." / "secret", chunk_size=100, overlap=10, allowed_root=root)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="sin symlinks")
def test_symlink_escaping_docs_root_is_rejected(tmp_path):
    root = tmp_path / "docs"
    _write(root / "a.md")
    _write(tmp_path / "secret.txt")
    (root / "leak.txt").symlink_to(tmp_path / "secret.txt")
    with pytest.raises(PermissionError):
        load_documents(root, chunk_size=100, overlap=10, allowed_root=root)


def test_subdirectory_of_docs_root_is_allowed_and_ids_use_relative_path(tmp_path):
    root = tmp_path / "docs"
    _write(root / "x" / "README.md")
    _write(root / "y" / "README.md")
    chunks = load_documents(root, chunk_size=100, overlap=10, allowed_root=root)
    assert sorted(c.chunk_id for c in chunks) == ["x/README.md:0", "y/README.md:0"]


class _FakeClient:
    def __init__(self):
        self.points = {}

    def collection_exists(self, name):
        return True

    def upsert(self, collection_name, points):
        for p in points:
            self.points[p.id] = p

    def delete(self, collection_name, points_selector):
        flt = points_selector.filter
        docs = set(flt.must[0].match.any)
        keep = set(flt.must_not[0].has_id)
        for pid in [pid for pid, p in self.points.items() if p.payload["document"] in docs and pid not in keep]:
            del self.points[pid]


def test_reingest_is_idempotent():
    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store.collection_name = "c"
    store.vector_size = 2
    store.client = _FakeClient()
    chunks = [DocumentChunk(document="d.md", chunk_id="d.md:0", text="t")]
    store.upsert_chunks(chunks, [[0.1, 0.2]])
    store.upsert_chunks(chunks, [[0.1, 0.2]])
    assert len(store.client.points) == 1
    uuid.UUID(next(iter(store.client.points)))


def test_same_file_via_root_or_subdirectory_gets_same_point_ids(tmp_path):
    root = tmp_path / "docs"
    _write(root / "sub" / "a.md")
    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store.collection_name = "c"
    store.vector_size = 2
    store.client = _FakeClient()
    for folder in (root, root / "sub"):
        chunks = load_documents(folder, chunk_size=100, overlap=10, allowed_root=root)
        store.upsert_chunks(chunks, [[0.1, 0.2]] * len(chunks))
    assert len(store.client.points) == 1


def test_reingesting_shorter_document_removes_stale_chunks(tmp_path):
    root = tmp_path / "docs"
    doc = root / "a.md"
    other = root / "b.md"
    _write(doc, "uno dos tres cuatro cinco seis siete ocho nueve diez " * 5)
    _write(other, "otro documento")
    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store.collection_name = "c"
    store.vector_size = 2
    store.client = _FakeClient()
    chunks = load_documents(root, chunk_size=60, overlap=10, allowed_root=root)
    store.upsert_chunks(chunks, [[0.1, 0.2]] * len(chunks))
    assert len(store.client.points) > 3
    _write(doc, "corto")
    chunks = load_documents(doc.parent, chunk_size=60, overlap=10, allowed_root=root)
    chunks = [c for c in chunks if c.document == str(doc.resolve())]
    store.upsert_chunks(chunks, [[0.1, 0.2]] * len(chunks))
    docs = sorted(p.payload["document"] for p in store.client.points.values())
    assert docs == [str(doc.resolve()), str(other.resolve())]


def test_legacy_relative_document_payloads_are_cleaned_up(tmp_path, monkeypatch):
    from qdrant_client.models import PointStruct

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "docs"
    _write(root / "a.md", "corto")
    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store.collection_name = "c"
    store.vector_size = 2
    store.client = _FakeClient()
    # Punto del esquema anterior: id aleatorio y ruta relativa al cwd de la app.
    legacy_id = str(uuid.uuid4())
    store.client.points[legacy_id] = PointStruct(
        id=legacy_id, vector=[0.1, 0.2], payload={"document": "data/docs/a.md", "chunk_id": "a.md:0", "text": "viejo"}
    )
    chunks = load_documents(root, chunk_size=100, overlap=10, allowed_root=root)
    store.upsert_chunks(chunks, [[0.1, 0.2]] * len(chunks))
    assert legacy_id not in store.client.points
    assert len(store.client.points) == 1

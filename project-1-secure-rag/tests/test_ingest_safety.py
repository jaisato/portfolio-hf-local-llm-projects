import os
import uuid

import pytest
from qdrant_client.models import HasIdCondition, IsEmptyCondition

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

        def matches(pid, payload, cond):
            if isinstance(cond, HasIdCondition):
                return pid in set(cond.has_id)
            if isinstance(cond, IsEmptyCondition):
                return payload.get(cond.is_empty.key) is None
            value = payload.get(cond.key)
            match = cond.match
            return value in set(match.any) if hasattr(match, "any") else value == match.value

        for pid in list(self.points):
            payload = self.points[pid].payload
            if all(matches(pid, payload, c) for c in flt.must or []) and not any(
                matches(pid, payload, c) for c in flt.must_not or []
            ):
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


def _memory_store():
    from qdrant_client import QdrantClient

    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store.collection_name = "c"
    store.vector_size = 3
    store.client = QdrantClient(":memory:")
    return store


def test_same_file_under_different_absolute_roots_gets_same_ids(tmp_path):
    from app.rag.vector_store import point_id

    ids = []
    for mount in ("host", "container"):
        root = tmp_path / mount / "docs"
        _write(root / "sub" / "a.md")
        chunks = load_documents(root, chunk_size=100, overlap=10, allowed_root=root)
        ids.append([point_id(c, root) for c in chunks])
    assert ids[0] == ids[1]


def test_full_root_ingest_removes_deleted_and_emptied_files(tmp_path, monkeypatch):
    from app.rag.service import RAGService
    from app.settings import Settings

    class Embedder:
        dimension = 3

        def encode(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "docs"
    _write(root / "keep.md", "se queda")
    _write(root / "gone.md", "se borra")
    _write(root / "sub" / "empty.md", "se vacia")
    store = _memory_store()
    service = RAGService(Settings(docs_root=str(root)), embedder=Embedder(), vector_store=store, llm=object())

    def documents():
        records, _ = store.client.scroll("c", limit=100, with_payload=True)
        return sorted(r.payload["document"] for r in records)

    service.ingest_path(str(root))
    assert documents() == ["gone.md", "keep.md", "sub/empty.md"]

    (root / "gone.md").unlink()
    (root / "sub" / "empty.md").write_text("", encoding="utf-8")
    # Ingerir una subcarpeta poda solo dentro de ella (sub/empty.md), no el resto.
    service.ingest_path(str(root / "sub"))
    assert documents() == ["gone.md", "keep.md"]
    service.ingest_path(str(root))
    assert documents() == ["keep.md"]


def test_prune_classifies_unmarked_legacy_points_by_path(tmp_path, monkeypatch):
    from qdrant_client.models import Distance, PointStruct, VectorParams

    from app.rag.service import RAGService
    from app.settings import Settings

    class Embedder:
        dimension = 3

        def encode(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "docs"
    _write(root / "keep.md", "se queda")
    store = _memory_store()
    store.client.create_collection("c", vectors_config=VectorParams(size=3, distance=Distance.COSINE))
    legacy_id = str(uuid.uuid4())
    # Resto antiguo con ruta relativa al cwd de otro corpus (fuera de DOCS_ROOT): se conserva.
    deleted_id = str(uuid.uuid4())
    absolute_id = str(uuid.uuid4())
    store.client.upsert(
        "c",
        points=[
            PointStruct(id=legacy_id, vector=[1.0, 0.0, 0.0], payload={"document": "otros/x.md"}),
            # Restos antiguos de ficheros de DOCS_ROOT borrados antes de actualizar.
            PointStruct(id=deleted_id, vector=[1.0, 0.0, 0.0], payload={"document": "data/docs/old.md"}),
            PointStruct(id=absolute_id, vector=[1.0, 0.0, 0.0], payload={"document": str(root / "sub" / "gone.md")}),
        ],
    )
    service = RAGService(Settings(docs_root=str(root)), embedder=Embedder(), vector_store=store, llm=object())
    service.ingest_path(str(root))
    records, _ = store.client.scroll("c", limit=100, with_payload=True)
    assert sorted(r.payload["document"] for r in records) == ["keep.md", "otros/x.md"]
    assert all(r.payload.get("key_scheme") == "corpus_v1" for r in records if r.id != legacy_id)


def _embedder():
    class Embedder:
        dimension = 3

        def encode(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

    return Embedder()


def test_container_path_legacy_points_are_removed_on_host_full_ingest(tmp_path, monkeypatch):
    from qdrant_client.models import Distance, PointStruct, VectorParams

    from app.rag.service import RAGService
    from app.settings import Settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LEGACY_DOCS_SUFFIX", raising=False)
    root = tmp_path / "data" / "docs"
    _write(root / "a.md", "sigue")
    store = _memory_store()
    store.client.create_collection("c", vectors_config=VectorParams(size=3, distance=Distance.COSINE))
    legacy = {
        str(uuid.uuid4()): "/app/data/docs/a.md",  # fichero actual, ingerido desde el contenedor
        str(uuid.uuid4()): "/app/data/docs/sub/borrado.md",  # fichero ya borrado
        str(uuid.uuid4()): "/srv/otros/x.md",  # otro corpus: se conserva
    }
    store.client.upsert(
        "c",
        points=[PointStruct(id=pid, vector=[1.0, 0.0, 0.0], payload={"document": doc}) for pid, doc in legacy.items()],
    )
    service = RAGService(Settings(docs_root=str(root)), embedder=_embedder(), vector_store=store, llm=object())
    # Como `make ingest`: CLI sin restricción, sobre DOCS_ROOT completo.
    service.ingest_path("data/docs", restrict_to_docs_root=False)
    records, _ = store.client.scroll("c", limit=100, with_payload=True)
    assert sorted(r.payload["document"] for r in records) == ["/srv/otros/x.md", "a.md"]


def test_reset_collection_drops_everything(tmp_path):
    from qdrant_client.models import Distance, PointStruct, VectorParams

    store = _memory_store()
    store.client.create_collection("c", vectors_config=VectorParams(size=3, distance=Distance.COSINE))
    store.client.upsert("c", points=[PointStruct(id=str(uuid.uuid4()), vector=[1.0, 0.0, 0.0], payload={"document": "x"})])
    store.reset_collection()
    assert store.client.count("c").count == 0


def test_legacy_alias_does_not_delete_nested_file_with_same_key(tmp_path, monkeypatch):
    # `a.md` en la raíz tiene como alias antiguo `data/docs/a.md` (relativo al cwd),
    # que es justo la clave del fichero anidado `<DOCS_ROOT>/data/docs/a.md`.
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "docs"
    _write(root / "a.md", "raiz")
    _write(root / "data" / "docs" / "a.md", "anidado")
    store = _memory_store()
    chunks = load_documents(root, chunk_size=100, overlap=10, allowed_root=root)
    store.upsert_chunks(chunks, [[1.0, 0.0, 0.0]] * len(chunks), corpus_root=root)
    records, _ = store.client.scroll("c", limit=100, with_payload=True)
    assert sorted(r.payload["document"] for r in records) == ["a.md", "data/docs/a.md"]


def test_single_file_with_unsupported_suffix_is_rejected(tmp_path):
    root = tmp_path / "docs"
    _write(root / "datos.csv", "a;b\n1;2")
    with pytest.raises(ValueError, match="no soportado"):
        load_documents(root / "datos.csv", chunk_size=100, overlap=10, allowed_root=root)

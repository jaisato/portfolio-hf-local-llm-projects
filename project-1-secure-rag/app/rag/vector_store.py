from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    MatchAny,
    PointStruct,
    VectorParams,
)

from app.rag.chunking import DocumentChunk


def corpus_key(chunk: DocumentChunk, corpus_root: str | Path | None = None) -> str:
    """Identidad del fichero independiente de dónde esté montado el corpus.

    Ruta relativa a DOCS_ROOT (resuelto) con separadores POSIX: así `make ingest`
    en el host y `/app/data/docs/...` en el contenedor dan la misma clave. Si no
    hay raíz o el fichero queda fuera de ella, se usa la ruta absoluta resuelta.
    """
    canonical = Path(chunk.document).resolve()
    if corpus_root is not None:
        try:
            return canonical.relative_to(Path(corpus_root).resolve()).as_posix()
        except ValueError:
            pass
    return canonical.as_posix()


def point_id(chunk: DocumentChunk, corpus_root: str | Path | None = None) -> str:
    """Id estable a partir de la clave de corpus del fichero y el índice del fragmento.

    `chunk_id` lleva la ruta relativa a la carpeta pedida en `/ingest`, así que no
    sirve como identidad; sólo se usa su sufijo numérico.
    """
    index = chunk.chunk_id.rsplit(":", 1)[-1]
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{corpus_key(chunk, corpus_root)}#{index}"))


def legacy_document_names(chunk: DocumentChunk) -> set[str]:
    """Valores de `document` que pudieron guardar esquemas anteriores para este fichero.

    La ruta tal cual llegaba (p. ej. `data/docs/a.md`, relativa al cwd de la app,
    con ids aleatorios), su forma relativa al cwd y la ruta absoluta resuelta.
    """
    canonical = Path(chunk.document).resolve()
    names = {chunk.document, canonical.as_posix()}
    try:
        names.add(canonical.relative_to(Path.cwd().resolve()).as_posix())
    except ValueError:
        pass
    return names


def _belongs_to_root(document: str, root: Path) -> bool:
    """Si un valor `document` guardado corresponde a un fichero bajo `root`.

    Las claves de corpus (y los restos relativos al cwd) son relativas; las
    absolutas cuentan solo si están dentro de la raíz.
    """
    path = Path(document)
    if not path.is_absolute():
        return not document.startswith("../")
    return path == root or root in path.parents


class QdrantVectorStore:
    def __init__(self, *, mode: str, url: str, local_path: str, collection_name: str, vector_size: int) -> None:
        self.collection_name = collection_name
        if mode == "local":
            self.client = QdrantClient(path=local_path)
        else:
            self.client = QdrantClient(url=url)
        self.vector_size = vector_size

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
        *,
        corpus_root: str | Path | None = None,
        full_root: bool = False,
    ) -> int:
        """Inserta los fragmentos y reconcilia los puntos obsoletos.

        Con `full_root=True` (se ha ingerido DOCS_ROOT completo) también se borran
        los puntos de ficheros bajo la raíz que ya no existen o ya no generan
        fragmentos (vaciados).
        """
        self.ensure_collection()
        points = []
        ids_by_document: dict[str, set[str]] = {}
        aliases_by_document: dict[str, set[str]] = {}
        for chunk, vector in zip(chunks, vectors, strict=True):
            key = corpus_key(chunk, corpus_root)
            pid = point_id(chunk, corpus_root)
            ids_by_document.setdefault(key, set()).add(pid)
            aliases_by_document.setdefault(key, {key}).update(legacy_document_names(chunk))
            points.append(
                PointStruct(
                    # Id determinista por documento y fragmento: reingestar el
                    # mismo corpus sobrescribe los puntos en vez de duplicarlos
                    # (con uuid4 cada `/ingest` multiplicaba los resultados).
                    id=pid,
                    vector=vector,
                    payload={
                        "document": key,
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.text,
                    },
                )
            )
        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)
        # Si un documento reingestado ahora tiene menos fragmentos, sus puntos de
        # índice superior quedaban huérfanos y seguían apareciendo en las búsquedas.
        # Se borran los puntos del documento (clave nueva o nombres antiguos) que no
        # están en el conjunto nuevo, después del upsert.
        for key, ids in ids_by_document.items():
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[FieldCondition(key="document", match=MatchAny(any=sorted(aliases_by_document[key])))],
                        must_not=[HasIdCondition(has_id=sorted(ids))],
                    )
                ),
            )
        if full_root and corpus_root is not None:
            self._prune_missing(Path(corpus_root).resolve(), set(ids_by_document))
        return len(points)

    def _prune_missing(self, root: Path, current_keys: set[str]) -> None:
        stale: list[Any] = []
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=["document"],
                with_vectors=False,
            )
            for record in records:
                document = str((record.payload or {}).get("document", ""))
                if document and document not in current_keys and _belongs_to_root(document, root):
                    stale.append(record.id)
            if offset is None:
                break
        if stale:
            self.client.delete(collection_name=self.collection_name, points_selector=stale)

    def search(self, query_vector: list[float], *, limit: int) -> list[dict[str, Any]]:
        self.ensure_collection()
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=limit,
                with_payload=True,
            )
            points = response.points
        except AttributeError:
            points = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=limit,
                with_payload=True,
            )
        results: list[dict[str, Any]] = []
        for point in points:
            payload = point.payload or {}
            results.append(
                {
                    "score": float(point.score),
                    "document": str(payload.get("document", "")),
                    "chunk_id": str(payload.get("chunk_id", "")),
                    "text": str(payload.get("text", "")),
                }
            )
        return results

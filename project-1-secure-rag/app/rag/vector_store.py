from __future__ import annotations

import os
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
    IsEmptyCondition,
    MatchAny,
    MatchValue,
    PayloadField,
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


#: Marca de los puntos cuya `document` es una clave de corpus (relativa a DOCS_ROOT).
#: Un `document` relativo sin ella es un resto antiguo relativo al cwd de la app:
#: la poda lo resuelve contra el cwd y solo lo toca si cae dentro de DOCS_ROOT.
KEY_SCHEME = "corpus_v1"


def legacy_docs_suffix(root: Path) -> str:
    """Tramo final de DOCS_ROOT que identifica el corpus en cualquier montaje.

    Por defecto, las dos últimas partes de la raíz resuelta (`/data/docs/`); se
    puede fijar con `LEGACY_DOCS_SUFFIX` si el montaje antiguo usaba otro nombre.
    """
    configured = os.getenv("LEGACY_DOCS_SUFFIX")
    tail = configured.strip("/") if configured else "/".join(root.parts[-2:])
    return f"/{tail}/"


def _prunable_key(document: str, key_scheme: Any, root: Path) -> tuple[str, bool] | None:
    """(clave de corpus, es_antiguo) de un punto guardado, o None si no es de DOCS_ROOT.

    Los puntos marcados (`KEY_SCHEME`) ya guardan la clave relativa. Los antiguos
    sin marca guardaban la ruta absoluta o relativa al cwd de la app: se resuelve y,
    si cae dentro de `root`, se traduce a su clave. Una ruta absoluta de otro
    montaje (p. ej. `/app/data/docs/a.md` en el contenedor frente a la ruta del
    host) se reconoce por el tramo final de la raíz (`legacy_docs_suffix`) y la
    clave es lo que sigue a su última aparición. Lo demás (otro corpus) se conserva.
    """
    if not document:
        return None
    path = Path(document)
    if key_scheme == KEY_SCHEME:
        return None if path.is_absolute() else (document, False)
    resolved = (path if path.is_absolute() else Path.cwd() / path).resolve()
    try:
        return resolved.relative_to(root).as_posix(), True
    except ValueError:
        pass
    if path.is_absolute():
        suffix = legacy_docs_suffix(root)
        posix = path.as_posix()
        if suffix in posix:
            key = posix.rsplit(suffix, 1)[1]
            if key and not key.startswith("../"):
                return key, True
    return None


class QdrantVectorStore:
    def __init__(self, *, mode: str, url: str, local_path: str, collection_name: str, vector_size: int) -> None:
        self.collection_name = collection_name
        if mode == "local":
            self.client = QdrantClient(path=local_path)
        else:
            self.client = QdrantClient(url=url)
        self.vector_size = vector_size

    def reset_collection(self) -> None:
        """Borra y recrea la colección (vía explícita para restos antiguos no reconciliables)."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self.ensure_collection()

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
        prune_prefix: str | None = None,
    ) -> int:
        """Inserta los fragmentos y reconcilia los puntos obsoletos.

        Con `prune_prefix` (prefijo de clave de corpus del subárbol ingerido; `""`
        para DOCS_ROOT completo) también se borran los puntos de ese subárbol cuyo
        fichero ya no existe o ya no genera fragmentos (vaciado).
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
                        "key_scheme": KEY_SCHEME,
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
            keep = [HasIdCondition(has_id=sorted(ids))]
            # Puntos marcados: solo los de exactamente esta clave que no están en el
            # conjunto nuevo (fragmentos que el fichero ya no genera).
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(key="document", match=MatchValue(value=key)),
                            FieldCondition(key="key_scheme", match=MatchValue(value=KEY_SCHEME)),
                        ],
                        must_not=keep,
                    )
                ),
            )
            # Nombres antiguos: solo puntos SIN marca. Un alias relativo al cwd
            # (`data/docs/a.md`) puede coincidir con la clave de otro fichero anidado
            # (`<DOCS_ROOT>/data/docs/a.md`), cuyos puntos marcados no se deben tocar.
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(key="document", match=MatchAny(any=sorted(aliases_by_document[key]))),
                            IsEmptyCondition(is_empty=PayloadField(key="key_scheme")),
                        ],
                        must_not=keep,
                    )
                ),
            )
        if prune_prefix is not None and corpus_root is not None:
            self._prune_missing(Path(corpus_root).resolve(), prune_prefix, set(ids_by_document))
        return len(points)

    def _prune_missing(self, root: Path, prefix: str, current_keys: set[str]) -> None:
        stale: list[Any] = []
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=["document", "key_scheme"],
                with_vectors=False,
            )
            for record in records:
                payload = record.payload or {}
                found = _prunable_key(str(payload.get("document", "")), payload.get("key_scheme"), root)
                if found is None:
                    continue
                key, legacy = found
                # Un punto antiguo del subárbol sobra siempre: o su fichero ya no está
                # o se acaba de reingerir con la clave nueva (sería un duplicado).
                if key.startswith(prefix) and (legacy or key not in current_keys):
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

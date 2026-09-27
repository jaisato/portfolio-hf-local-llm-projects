from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.rag.chunking import DocumentChunk


def point_id(chunk: DocumentChunk) -> str:
    """Id estable a partir de la identidad canónica del fichero y el índice del fragmento.

    `chunk_id` lleva la ruta relativa a la carpeta pedida en `/ingest`, así que
    ingerir el mismo fichero desde la raíz o desde una subcarpeta daba ids
    distintos y duplicaba puntos. Se usa la ruta absoluta resuelta del documento
    y sólo el sufijo numérico del fragmento.
    """
    canonical = Path(chunk.document).resolve().as_posix()
    index = chunk.chunk_id.rsplit(":", 1)[-1]
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{canonical}#{index}"))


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

    def upsert_chunks(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> int:
        self.ensure_collection()
        points = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            points.append(
                PointStruct(
                    # Id determinista por documento y fragmento: reingestar el
                    # mismo corpus sobrescribe los puntos en vez de duplicarlos
                    # (con uuid4 cada `/ingest` multiplicaba los resultados).
                    id=point_id(chunk),
                    vector=vector,
                    payload={
                        "document": chunk.document,
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.text,
                    },
                )
            )
        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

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

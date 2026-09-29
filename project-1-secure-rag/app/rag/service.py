from __future__ import annotations

from pathlib import Path

from app.rag.chunking import load_documents
from app.rag.embeddings import Embedder
from app.rag.guardrails import compact_source_text, validate_question
from app.rag.llm import LocalLLM
from app.rag.prompts import build_messages
from app.rag.vector_store import QdrantVectorStore
from app.schemas import AskResponse, SourceChunk
from app.settings import Settings


class RAGService:
    def __init__(self, settings: Settings, *, embedder=None, vector_store=None, llm=None) -> None:
        self.settings = settings
        self.embedder = embedder or Embedder(settings.embedding_model, local_files_only=not settings.allow_remote_models)
        self.vector_store = vector_store or QdrantVectorStore(
            mode=settings.qdrant_mode,
            url=settings.qdrant_url,
            local_path=settings.qdrant_local_path,
            collection_name=settings.collection_name,
            vector_size=self.embedder.dimension,
        )
        self.llm = llm or LocalLLM(
            settings.llm_model,
            max_new_tokens=settings.max_new_tokens,
            enable_4bit=settings.enable_4bit,
            local_files_only=not settings.allow_remote_models,
        )

    def ingest_path(self, docs_path: str, *, restrict_to_docs_root: bool = True) -> int:
        chunks = load_documents(
            docs_path,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
            allowed_root=self.settings.docs_root if restrict_to_docs_root else None,
        )
        vectors = self.embedder.encode([chunk.text for chunk in chunks]) if chunks else []
        docs_root = Path(self.settings.docs_root).resolve()
        requested = Path(docs_path) if Path(docs_path).is_absolute() else Path.cwd() / docs_path
        return self.vector_store.upsert_chunks(
            chunks,
            vectors,
            corpus_root=docs_root,
            # También desde la CLI: si la carpeta está dentro de DOCS_ROOT, se sabe
            # qué ficheros ya no existen en ese subárbol.
            prune_prefix=self._prune_prefix(requested, docs_root),
        )

    @staticmethod
    def _prune_prefix(requested: Path, docs_root: Path) -> str | None:
        """Prefijo de clave de corpus del subárbol ingerido (`""` = DOCS_ROOT entero).

        Se sabe qué ficheros ya no existen dentro de la carpeta ingerida, así que la
        poda se limita a ese subárbol; nunca toca el resto del corpus.
        """
        resolved = requested.resolve()
        if resolved == docs_root:
            return ""
        try:
            relative = resolved.relative_to(docs_root)
        except ValueError:
            return None
        if not resolved.is_dir():
            return None
        return relative.as_posix() + "/"

    def ask(self, question: str, *, top_k: int | None = None) -> AskResponse:
        warnings = validate_question(question, max_chars=self.settings.request_max_chars)
        query_vector = self.embedder.encode([question])[0]
        raw_results = self.vector_store.search(query_vector, limit=top_k or self.settings.top_k)
        sources = [
            SourceChunk(
                source_id=f"S{idx}",
                document=item["document"],
                chunk_id=item["chunk_id"],
                score=item["score"],
                text=compact_source_text(item["text"]),
            )
            for idx, item in enumerate(raw_results, start=1)
        ]
        if not sources:
            return AskResponse(answer="No consta en los documentos indexados.", sources=[], warnings=warnings)
        messages = build_messages(question, sources)
        answer = self.llm.generate(messages)
        return AskResponse(answer=answer, sources=sources, warnings=warnings)

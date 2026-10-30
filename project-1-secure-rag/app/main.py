from functools import lru_cache

import structlog
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from app.logging_config import configure_logging
from app.rag.service import RAGService
from app.schemas import AskRequest, AskResponse, IngestRequest, IngestResponse
from app.settings import get_settings

settings = get_settings()
configure_logging(settings.log_level)
log = structlog.get_logger()

app = FastAPI(title="Secure RAG HF Qdrant", version="0.1.0")
Instrumentator().instrument(app).expose(app)

ASK_COUNTER = Counter("rag_ask_total", "Total RAG ask requests")
INGEST_COUNTER = Counter("rag_ingest_total", "Total RAG ingest requests")
RAG_LATENCY = Histogram("rag_pipeline_seconds", "End-to-end RAG pipeline latency")

# Los 500 devolvían `str(exc)` al cliente: rutas del servidor, URLs internas de
# Qdrant o trazas de transformers. El detalle completo queda en el log
# (`log.exception`); al cliente sólo le sirve saber que falló el servidor.
INTERNAL_ERROR_DETAIL = "Error interno; consulta los logs del servicio."


@lru_cache
def get_service() -> RAGService:
    return RAGService(settings)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "env": settings.app_env}


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    try:
        count = get_service().ingest_path(request.docs_path)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - API boundary
        log.exception("ingest_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=INTERNAL_ERROR_DETAIL) from exc
    INGEST_COUNTER.inc()
    return IngestResponse(chunks_indexed=count, collection_name=settings.collection_name)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    ASK_COUNTER.inc()
    with RAG_LATENCY.time():
        try:
            return get_service().ask(request.question, top_k=request.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - API boundary
            log.exception("ask_failed", error=str(exc))
            raise HTTPException(status_code=500, detail=INTERNAL_ERROR_DETAIL) from exc

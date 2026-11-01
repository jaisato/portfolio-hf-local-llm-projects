import logging
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from app.agent import Agent
from app.config import get_settings
from app.models import RunRequest, RunResult
from app.telemetry import configure_tracing

log = logging.getLogger(__name__)

INTERNAL_ERROR_DETAIL = "Error interno al ejecutar la tarea."

settings = get_settings()
configure_tracing(settings.otel_exporter_otlp_endpoint)
app = FastAPI(title="Agent Sandbox Observability", version="0.1.0")


@lru_cache
def get_agent() -> Agent:
    return Agent(settings)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "backend": settings.sandbox_backend}


@app.get("/skills")
def skills():
    return [skill.__dict__ for skill in get_agent().registry.list()]


@app.post("/run", response_model=RunResult)
def run(request: RunRequest) -> RunResult:
    # Sólo los errores de la petición (skill desconocida, input demasiado largo,
    # política incumplida) son un 400 con su mensaje. El resto -Docker caído,
    # el planner sin modelo...- era también un 400 con el texto de la
    # excepción, que lleva rutas, el socket de Docker o la URL del daemon: ahora
    # es un 500 genérico y el detalle va al log.
    try:
        return get_agent().run(request.task, request.inputs)
    except (ValueError, KeyError) as exc:
        detail = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        raise HTTPException(status_code=400, detail=str(detail)) from exc
    except Exception as exc:  # noqa: BLE001
        log.exception("Fallo al ejecutar la tarea")
        raise HTTPException(status_code=500, detail=INTERNAL_ERROR_DETAIL) from exc

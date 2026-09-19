from functools import lru_cache

from fastapi import FastAPI, HTTPException

from app.agent import Agent
from app.config import get_settings
from app.models import RunRequest, RunResult
from app.telemetry import configure_tracing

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
    try:
        return get_agent().run(request.task, request.inputs)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

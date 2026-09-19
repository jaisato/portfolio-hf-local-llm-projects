from __future__ import annotations

import json

import typer
from rich import print

from app.agent import Agent
from app.config import get_settings
from app.telemetry import configure_tracing

cli = typer.Typer()


@cli.command()
def main(task: str = typer.Option(..., "--task", "-t")) -> None:
    settings = get_settings()
    configure_tracing(settings.otel_exporter_otlp_endpoint)
    result = Agent(settings).run(task)
    print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    cli()

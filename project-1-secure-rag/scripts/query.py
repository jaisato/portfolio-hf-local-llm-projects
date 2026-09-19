from __future__ import annotations

import json

import typer

from app.rag.service import RAGService
from app.settings import get_settings

app = typer.Typer()


@app.command()
def ask(question: str = typer.Option(..., help="Pregunta para el RAG"), top_k: int | None = None) -> None:
    response = RAGService(get_settings()).ask(question, top_k=top_k)
    typer.echo(json.dumps(response.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()

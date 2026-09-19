from __future__ import annotations

import typer

from app.rag.service import RAGService
from app.settings import get_settings

app = typer.Typer()


@app.command()
def ingest(docs_path: str = typer.Option("data/docs", help="Ruta a PDFs, Markdown o TXT")) -> None:
    settings = get_settings()
    service = RAGService(settings)
    count = service.ingest_path(docs_path)
    typer.echo(f"Indexados {count} chunks en colección {settings.collection_name}")


if __name__ == "__main__":
    app()

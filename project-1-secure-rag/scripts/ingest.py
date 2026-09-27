from __future__ import annotations

import typer

from app.rag.service import RAGService
from app.settings import get_settings

app = typer.Typer()


@app.command()
def ingest(docs_path: str = typer.Option("data/docs", help="Ruta a PDFs, Markdown o TXT")) -> None:
    settings = get_settings()
    service = RAGService(settings)
    # CLI local: quien la ejecuta ya tiene acceso al disco, así que puede
    # indexar cualquier ruta. El límite `DOCS_ROOT` se aplica sólo a la API.
    count = service.ingest_path(docs_path, restrict_to_docs_root=False)
    typer.echo(f"Indexados {count} chunks en colección {settings.collection_name}")


if __name__ == "__main__":
    app()

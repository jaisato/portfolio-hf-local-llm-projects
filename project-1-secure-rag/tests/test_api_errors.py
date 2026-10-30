import pytest

pytest.importorskip("prometheus_fastapi_instrumentator")
pytest.importorskip("structlog")

from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402


class ExplodingService:
    def ask(self, question, *, top_k=None):
        raise RuntimeError("Connection refused: http://qdrant-interno:6333 /srv/secret/path")

    def ingest_path(self, docs_path):
        raise RuntimeError("/srv/secret/path no se pudo leer")


def test_internal_errors_do_not_leak_details(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "get_service", lambda: ExplodingService())
    client = TestClient(main.app)

    for response in (
        client.post("/ask", json={"question": "¿Qué tal?"}),
        client.post("/ingest", json={"docs_path": "data/docs"}),
    ):
        assert response.status_code == 500
        assert "secret" not in response.text
        assert "qdrant-interno" not in response.text
        assert response.json()["detail"] == main.INTERNAL_ERROR_DETAIL


class RejectingService:
    def ingest_path(self, docs_path):
        raise ValueError("Formato no soportado: datos.csv (solo .md, .txt y .pdf)")


def test_unsupported_document_format_is_a_400(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "get_service", lambda: RejectingService())
    client = TestClient(main.app)
    response = client.post("/ingest", json={"docs_path": "data/docs/datos.csv"})
    assert response.status_code == 400
    assert "no soportado" in response.json()["detail"]

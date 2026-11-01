import pytest

pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402


class _Agent:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def run(self, task, inputs):
        raise self.exc


def _post(monkeypatch: pytest.MonkeyPatch, exc: Exception):
    monkeypatch.setattr(main, "get_agent", lambda: _Agent(exc))
    return TestClient(main.app).post("/run", json={"task": "cuenta palabras: uno dos"})


def test_internal_errors_are_a_generic_500(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _post(monkeypatch, RuntimeError("Error while fetching server API version: unix:///var/run/docker.sock"))
    assert response.status_code == 500
    assert "docker.sock" not in response.text
    assert response.json()["detail"] == main.INTERNAL_ERROR_DETAIL


def test_request_errors_stay_a_400_with_their_message(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _post(monkeypatch, ValueError("Input text excede max_length=5000"))
    assert response.status_code == 400
    assert "max_length" in response.json()["detail"]


def test_unknown_skill_is_a_400_without_quotes(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _post(monkeypatch, KeyError("Skill no encontrada: nada"))
    assert response.status_code == 400
    assert response.json()["detail"] == "Skill no encontrada: nada"

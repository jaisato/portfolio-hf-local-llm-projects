from app.rag.service import RAGService
from app.settings import Settings


class FakeEmbedder:
    dimension = 3

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]


class FakeStore:
    def search(self, query_vector, *, limit):
        return [
            {"score": 0.9, "document": "doc.md", "chunk_id": "doc.md:0", "text": "Devoluciones en 30 días."}
        ]


class FakeLLM:
    def generate(self, messages):
        assert "[S1]" in messages[-1]["content"]
        return "Las devoluciones se aceptan durante 30 días. [S1]"


def test_rag_service_returns_citations() -> None:
    service = RAGService(Settings(), embedder=FakeEmbedder(), vector_store=FakeStore(), llm=FakeLLM())
    response = service.ask("¿Cuánto dura la devolución?")
    assert "[S1]" in response.answer
    assert response.sources[0].source_id == "S1"

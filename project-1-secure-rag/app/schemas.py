from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    source_id: str
    document: str
    chunk_id: str
    score: float
    text: str = Field(max_length=1200)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=12)


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    warnings: list[str] = []


class IngestRequest(BaseModel):
    docs_path: str = "data/docs"


class IngestResponse(BaseModel):
    chunks_indexed: int
    collection_name: str

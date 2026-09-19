from app.rag.chunking import chunk_text


def test_chunk_text_overlap() -> None:
    chunks = chunk_text("a" * 1200, chunk_size=500, overlap=100)
    assert len(chunks) == 3
    assert all(len(c) <= 500 for c in chunks)


def test_empty_text_returns_no_chunks() -> None:
    assert chunk_text("\n \n", chunk_size=100, overlap=10) == []



def test_invalid_chunk_parameters_are_rejected():
    import pytest
    for size, overlap in [(0, 0), (-1, 0), (4, -1), (4, 4)]:
        with pytest.raises(ValueError):
            chunk_text("abcdef", chunk_size=size, overlap=overlap)

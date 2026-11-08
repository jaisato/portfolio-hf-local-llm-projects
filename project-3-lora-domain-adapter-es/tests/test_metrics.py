import pytest

from lora_domain_adapter.metrics import exact_match, rouge_l


def test_exact_match_normalizes_spaces() -> None:
    assert exact_match("Hola   mundo", "hola mundo") == 1.0


def test_rouge_l_positive() -> None:
    assert rouge_l("devolución en 30 días", "devolución durante 30 días") > 0


def _write_rows(path, n: int) -> None:
    import json

    path.write_text(
        "\n".join(json.dumps({"instruction": f"q{i}", "output": f"a{i}"}) for i in range(n)) + "\n",
        encoding="utf-8",
    )


def test_select_eval_rows_prefers_the_eval_split_saved_by_train(tmp_path) -> None:
    from lora_domain_adapter.evaluate import select_eval_rows

    train = tmp_path / "train.jsonl"
    _write_rows(train, 6)
    out = tmp_path / "out"
    out.mkdir()
    _write_rows(out / "eval.jsonl", 3)  # el tramo retenido que deja `train`
    rows = select_eval_rows({"train_file": str(train), "output_dir": str(out)}, max_samples=2)
    assert [r["instruction"] for r in rows] == ["q0", "q1"]


def test_select_eval_rows_reproduces_the_training_split_without_saved_file(tmp_path) -> None:
    datasets = pytest.importorskip("datasets")
    from lora_domain_adapter.evaluate import select_eval_rows

    train = tmp_path / "train.jsonl"
    _write_rows(train, 20)
    cfg = {"train_file": str(train), "output_dir": str(tmp_path / "out"), "test_size": 0.25, "seed": 7}
    rows = select_eval_rows(cfg, max_samples=50)
    from lora_domain_adapter.data import split_train_eval

    dataset = datasets.load_dataset("json", data_files=str(train), split="train")
    _, expected = split_train_eval(dataset, test_size=0.25, seed=7)  # el mismo que usa `train`
    assert [r["instruction"] for r in rows] == list(expected["instruction"])
    assert len(rows) == 5


def test_write_jsonl_round_trips_rows(tmp_path) -> None:
    import json

    from lora_domain_adapter.data import write_jsonl

    path = tmp_path / "out" / "eval.jsonl"
    rows = [{"instruction": "¿Plazo de devolución?", "output": "30 días"}]
    assert write_jsonl(rows, path) == 1
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == rows


def test_select_eval_rows_raises_when_explicit_eval_file_missing(tmp_path) -> None:
    import pytest

    from lora_domain_adapter.evaluate import select_eval_rows

    with pytest.raises(FileNotFoundError):
        select_eval_rows({"eval_file": str(tmp_path / "missing.jsonl")})


def test_rouge_l_ignores_trailing_punctuation() -> None:
    assert rouge_l("hola.", "hola") == 1.0


@pytest.fixture(params=["rouge_score", "fallback"])
def rouge_backend(request, monkeypatch):
    from lora_domain_adapter import metrics

    if request.param == "rouge_score":
        if metrics.rouge_scorer is None:
            pytest.skip("rouge_score no instalado")
    else:
        monkeypatch.setattr(metrics, "rouge_scorer", None)
    return metrics.rouge_l


def test_rouge_l_does_not_split_words_at_accents(rouge_backend) -> None:
    # Con [a-z0-9] «información» y «formación» compartían el trozo «n».
    assert rouge_backend("información", "formación") == 0.0
    # «camión» es una palabra, no «cami» + «n»: 1 de 2 palabras en cada lado.
    assert rouge_backend("camión rápido", "camión lento") == pytest.approx(0.5)


def test_rouge_l_identical_spanish_text_is_one(rouge_backend) -> None:
    assert rouge_backend("La devolución tarda 30 días.", "la devolución tarda 30 días") == pytest.approx(1.0)

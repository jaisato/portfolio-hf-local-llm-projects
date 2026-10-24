from lora_domain_adapter.metrics import exact_match, rouge_l


def test_exact_match_normalizes_spaces() -> None:
    assert exact_match("Hola   mundo", "hola mundo") == 1.0


def test_rouge_l_positive() -> None:
    assert rouge_l("devolución en 30 días", "devolución durante 30 días") > 0


def test_select_eval_rows_prefers_eval_file_or_held_out_tail(tmp_path) -> None:
    import json

    from lora_domain_adapter.evaluate import select_eval_rows

    train = tmp_path / "train.jsonl"
    train.write_text(
        "\n".join(
            json.dumps({"instruction": f"q{i}", "output": f"a{i}"}) for i in range(6)
        ),
        encoding="utf-8",
    )
    rows = select_eval_rows({"train_file": str(train)}, max_samples=2)
    assert [r["instruction"] for r in rows] == ["q4", "q5"]

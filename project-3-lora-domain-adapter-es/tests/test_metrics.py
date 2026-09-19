from lora_domain_adapter.metrics import exact_match, rouge_l


def test_exact_match_normalizes_spaces() -> None:
    assert exact_match("Hola   mundo", "hola mundo") == 1.0


def test_rouge_l_positive() -> None:
    assert rouge_l("devolución en 30 días", "devolución durante 30 días") > 0

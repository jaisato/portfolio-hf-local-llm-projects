import json
from pathlib import Path


def test_seed_dataset_format() -> None:
    path = Path("data/raw/ecommerce_es_seed.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows
    assert {"instruction", "input", "output", "category"}.issubset(rows[0])


def test_missing_or_empty_training_text_is_rejected_before_tokenization():
    from unittest.mock import Mock
    import pytest
    from lora_domain_adapter.data import build_chat_text
    tokenizer = Mock()
    for field in ["instruction", "output"]:
        for value in [None, "", "   "]:
            row = {"instruction": "question", "output": "answer", field: value}
            with pytest.raises(ValueError, match=field):
                build_chat_text(row, tokenizer, "system")
    tokenizer.apply_chat_template.assert_not_called()


def test_valid_chat_keeps_context_and_target():
    from unittest.mock import Mock
    from lora_domain_adapter.data import build_chat_text
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = "formatted"
    text = build_chat_text({"instruction": "question", "input": "context", "output": "answer"}, tokenizer, "system")
    assert text == "formatted"
    messages = tokenizer.apply_chat_template.call_args.args[0]
    assert "context" in messages[1]["content"]
    assert messages[2] == {"role": "assistant", "content": "answer"}

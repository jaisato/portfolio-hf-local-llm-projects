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


def test_tokenized_dataset_leaves_labels_to_the_collator():
    from lora_domain_adapter.data import tokenize_dataset

    class FakeDataset:
        def __init__(self, rows):
            self.rows = rows

        @property
        def column_names(self):
            return list(self.rows[0].keys())

        def map(self, fn, batched=False, remove_columns=None):
            remove = set(remove_columns or [])
            if batched:
                batch = {k: [r[k] for r in self.rows] for k in self.column_names}
                out = fn(batch)
                return FakeDataset([{k: out[k][i] for k in out} for i in range(len(self.rows))])
            rows = [{**r, **fn(r)} for r in self.rows]
            rows = [{k: v for k, v in r.items() if k not in remove} for r in rows]
            return FakeDataset(rows)

    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
            return " ".join(m["content"] for m in messages)

        def __call__(self, texts, truncation, max_length):
            ids = [[1] * min(len(t.split()), max_length) for t in texts]
            return {"input_ids": ids, "attention_mask": [[1] * len(i) for i in ids]}

    ds = FakeDataset([
        {"instruction": "a", "input": "", "output": "b"},
        {"instruction": "a larger question", "input": "", "output": "b c d"},
    ])
    out = tokenize_dataset(ds, FakeTokenizer(), system_prompt="s", max_seq_length=64)
    assert "labels" not in out.column_names
    assert [len(r["input_ids"]) for r in out.rows] == [3, 7]


def test_evaluation_uses_the_training_user_turn(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from lora_domain_adapter.data import build_chat_text, build_user_content

    row = {"instruction": "question", "input": "context", "output": "answer"}
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = "formatted"
    build_chat_text(row, tokenizer, "system")
    trained_user_turn = tokenizer.apply_chat_template.call_args.args[0][1]["content"]
    assert build_user_content(row) == trained_user_turn


def test_eval_file_blank_lines_are_skipped(tmp_path):
    from lora_domain_adapter.evaluate import select_eval_rows

    eval_file = tmp_path / "eval.jsonl"
    eval_file.write_text('{"instruction": "a", "output": "b"}\n\n{"instruction": "c", "output": "d"}\n\n', encoding="utf-8")
    rows = select_eval_rows({"eval_file": str(eval_file)}, max_samples=5)
    assert [r["instruction"] for r in rows] == ["a", "c"]

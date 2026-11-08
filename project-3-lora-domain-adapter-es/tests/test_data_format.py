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


class CharChatTokenizer:
    """Tokenizador de juguete: un id por carácter y una plantilla tipo ChatML/Qwen3."""

    eos = "\x03"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        text = "".join(f"<{m['role']}>{m['content']}{self.eos}" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, texts, truncation, max_length):
        ids = [[ord(c) for c in t][:max_length] for t in texts]
        return {"input_ids": ids, "attention_mask": [[1] * len(i) for i in ids]}


def test_loss_only_covers_the_answer_and_its_eos():
    from datasets import Dataset

    from lora_domain_adapter.data import IGNORE_INDEX, tokenize_dataset

    ds = Dataset.from_list([{"instruction": "pregunta", "input": "", "output": "respuesta"}])
    row = tokenize_dataset(ds, CharChatTokenizer(), system_prompt="sys", max_seq_length=512)[0]
    assert len(row["labels"]) == len(row["input_ids"])
    trained = "".join(chr(i) for i, label in zip(row["input_ids"], row["labels"], strict=True) if label != IGNORE_INDEX)
    # Ni el system prompt ni la pregunta cuentan para la pérdida; el EOS que cierra la respuesta sí.
    assert trained == "respuesta" + CharChatTokenizer.eos
    masked = [label for label in row["labels"] if label == IGNORE_INDEX]
    assert len(masked) == len("<system>sys\x03<user>pregunta\x03<assistant>")


def test_rows_without_answer_tokens_are_dropped():
    from datasets import Dataset

    from lora_domain_adapter.data import tokenize_dataset

    ds = Dataset.from_list([
        {"instruction": "pregunta muy larga " * 10, "input": "", "output": "respuesta"},
        {"instruction": "corta", "input": "", "output": "si"},
    ])
    out = tokenize_dataset(ds, CharChatTokenizer(), system_prompt="sys", max_seq_length=40)
    # La primera no deja sitio para la respuesta dentro de max_seq_length: se descarta.
    assert len(out) == 1
    assert "".join(chr(i) for i in out[0]["input_ids"]).startswith("<system>sys")


def test_collator_pads_labels_with_ignore_index():
    pytest = __import__("pytest")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    from lora_domain_adapter.data import IGNORE_INDEX, make_collator

    backend = Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1, "a": 2, "b": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>")
    tokenizer.padding_side = "right"
    features = [
        {"input_ids": [2, 3, 2], "attention_mask": [1, 1, 1], "labels": [IGNORE_INDEX, 3, 2]},
        {"input_ids": [2], "attention_mask": [1], "labels": [2]},
    ]
    batch = make_collator(tokenizer, return_tensors="np")(features)
    assert batch["input_ids"].shape == batch["labels"].shape == (2, 8)  # pad_to_multiple_of=8
    assert batch["labels"][1].tolist() == [2] + [IGNORE_INDEX] * 7
    assert batch["attention_mask"][1].tolist() == [1] + [0] * 7


def _rows_with_duplicates():
    rows = [{"instruction": "Responde.", "input": "No he recibido el seguimiento.", "output": "Revisa spam."}] * 30
    rows += [
        {"instruction": "Responde.", "input": f"Quiero devolver el pedido {i}.", "output": "Tienes 30 días."}
        for i in range(20)
    ]
    rows += [{"instruction": "Responde.", "input": "Quiero devolver el pedido 3. ", "output": "Tienes 30 días."}]
    return rows


def test_split_never_puts_the_same_question_on_both_sides():
    from datasets import Dataset

    from lora_domain_adapter.data import prompt_key, split_train_eval

    ds = Dataset.from_list(_rows_with_duplicates())
    for seed in range(5):
        train, held_out = split_train_eval(ds, test_size=0.2, seed=seed)
        train_keys = {prompt_key(r) for r in train}
        eval_keys = [prompt_key(r) for r in held_out]
        assert not train_keys & set(eval_keys)
        assert len(eval_keys) == len(set(eval_keys))  # una fila por pregunta
        # 1 + 20 preguntas distintas («pedido 3. » es la misma que «pedido 3.»). Con el reparto
        # por filas de antes, las 30 copias de la misma consulta caían a los dos lados.
        assert len(train_keys) + len(eval_keys) == 21
    # Determinista con la misma semilla.
    assert split_train_eval(ds, test_size=0.2, seed=7)[1]["input"] == split_train_eval(ds, test_size=0.2, seed=7)[1]["input"]


def test_split_needs_two_distinct_questions():
    from datasets import Dataset

    from lora_domain_adapter.data import split_train_eval

    ds = Dataset.from_list(_rows_with_duplicates()[:30])
    pytest = __import__("pytest")
    with pytest.raises(ValueError, match="dos preguntas"):
        split_train_eval(ds, test_size=0.2, seed=0)


def test_held_out_rows_are_the_training_eval_split(tmp_path):
    from datasets import Dataset

    from lora_domain_adapter.data import held_out_rows, split_train_eval, write_jsonl

    rows = _rows_with_duplicates()
    train_file = tmp_path / "train.jsonl"
    write_jsonl(rows, train_file)
    cfg = {"train_file": str(train_file), "test_size": 0.25, "seed": 3}
    _, expected = split_train_eval(Dataset.from_list(rows), test_size=0.25, seed=3)
    assert held_out_rows(cfg) == [dict(r) for r in expected]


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

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from datasets import Dataset


def load_jsonl_dataset(path: str | Path) -> Dataset:
    from datasets import load_dataset
    ds = load_dataset("json", data_files=str(path), split="train")
    required = {"instruction", "output"}
    missing = required - set(ds.column_names)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")
    return ds


def held_out_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """El tramo de evaluación tal y como lo separa el entrenamiento: mismo split y semilla.

    `train_test_split` baraja, así que las últimas filas de `train_file` no son el
    tramo retenido: casi todas están en el de entrenamiento.
    """
    dataset = load_jsonl_dataset(cfg["train_file"])
    split = dataset.train_test_split(
        test_size=float(cfg.get("test_size", 0.1)), seed=int(cfg.get("seed", 42))
    )
    return [dict(row) for row in split["test"]]


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> int:
    """Escribe filas como JSONL (una por línea) y devuelve cuántas ha escrito."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
            n += 1
    return n


def build_user_content(example: dict[str, Any]) -> str:
    """El turno `user` de un ejemplo: la instrucción y, si hay, el contexto.

    Lo usan el entrenamiento y la evaluación; si cada uno lo arma a su manera, la
    evaluación mide al adaptador con un formato de prompt que no vio al entrenar.
    """
    user_content = str(example["instruction"]).strip()
    if example.get("input"):
        user_content += "\n\nContexto del cliente:\n" + str(example["input"]).strip()
    return user_content


def build_chat_text(example: dict[str, Any], tokenizer, system_prompt: str) -> str:
    for field in ("instruction", "output"):
        if not isinstance(example.get(field), str) or not example[field].strip():
            raise ValueError(f"{field} debe ser texto no vacío")
    user_content = build_user_content(example)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": str(example["output"]).strip()},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def tokenize_dataset(ds: Dataset, tokenizer, *, system_prompt: str, max_seq_length: int) -> Dataset:
    def to_text(example):
        return {"text": build_chat_text(example, tokenizer, system_prompt)}

    def tok(batch):
        # Sin columna `labels`: DataCollatorForLanguageModeling(mlm=False) la
        # crea a partir de input_ids ya rellenados. Si se precalcula aquí, el
        # colador la pasa tal cual a `tokenizer.pad`, que no la rellena, y
        # cualquier lote con longitudes distintas (la evaluación usa 8 por
        # defecto) fallaba al convertir las etiquetas en tensor.
        return tokenizer(batch["text"], truncation=True, max_length=max_seq_length)

    text_ds = ds.map(to_text, remove_columns=[])
    return text_ds.map(tok, batched=True, remove_columns=text_ds.column_names)

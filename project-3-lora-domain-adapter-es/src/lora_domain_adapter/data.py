from __future__ import annotations

import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from datasets import Dataset

# Etiqueta que ignora la pérdida de transformers.
IGNORE_INDEX = -100


def load_jsonl_dataset(path: str | Path) -> Dataset:
    from datasets import load_dataset
    ds = load_dataset("json", data_files=str(path), split="train")
    required = {"instruction", "output"}
    missing = required - set(ds.column_names)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")
    return ds


def prompt_key(example: dict[str, Any]) -> str:
    """El turno `user` normalizado: dos filas con la misma clave son la misma pregunta."""
    return " ".join(build_user_content(example).casefold().split())


def split_train_eval(dataset: Dataset, *, test_size: float, seed: int) -> tuple[Dataset, Dataset]:
    """Separa train y eval sin que una misma pregunta quede a los dos lados.

    `train_test_split` reparte filas, y el dataset de `scripts/make_dataset.py` repite
    prompts idénticos (de 120 filas, unas 30 son la misma consulta de seguimiento): casi
    cada fila de eval tenía su gemela exacta en train, así que la `eval_loss` del
    entrenamiento y el ROUGE-L/EM de `evaluate` medían memoria, no generalización. Aquí
    se reparten las preguntas distintas (barajadas con `seed`; `test_size` es la
    fracción de ellas que va a eval) y cada fila sigue a la suya. En eval queda una fila
    por pregunta: las copias no aportan nada a la medida y pesarían en la media.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size debe estar en (0, 1): {test_size}")
    keys = [prompt_key(row) for row in dataset]
    distinct = sorted(set(keys))
    if len(distinct) < 2:
        raise ValueError("Hacen falta al menos dos preguntas distintas para separar train y eval")
    random.Random(seed).shuffle(distinct)
    n_eval = min(max(1, round(test_size * len(distinct))), len(distinct) - 1)
    eval_keys = set(distinct[:n_eval])

    train_idx = [i for i, key in enumerate(keys) if key not in eval_keys]
    eval_idx: list[int] = []
    seen: set[str] = set()
    for i, key in enumerate(keys):
        if key in eval_keys and key not in seen:
            seen.add(key)
            eval_idx.append(i)
    return dataset.select(train_idx), dataset.select(eval_idx)


def held_out_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """El tramo de evaluación tal y como lo separa el entrenamiento: mismo split y semilla.

    El reparto baraja, así que las últimas filas de `train_file` no son el tramo
    retenido: casi todas están en el de entrenamiento.
    """
    dataset = load_jsonl_dataset(cfg["train_file"])
    _, held_out = split_train_eval(
        dataset, test_size=float(cfg.get("test_size", 0.1)), seed=int(cfg.get("seed", 42))
    )
    return [dict(row) for row in held_out]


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


def _render(tokenizer, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def _prompt_messages(example: dict[str, Any], system_prompt: str) -> list[dict[str, str]]:
    for field in ("instruction", "output"):
        if not isinstance(example.get(field), str) or not example[field].strip():
            raise ValueError(f"{field} debe ser texto no vacío")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": build_user_content(example)},
    ]


def build_chat_text(example: dict[str, Any], tokenizer, system_prompt: str) -> str:
    """La conversación completa (system, user y la respuesta objetivo) con la plantilla."""
    messages = _prompt_messages(example, system_prompt)
    messages.append({"role": "assistant", "content": str(example["output"]).strip()})
    return _render(tokenizer, messages, add_generation_prompt=False)


def build_prompt_text(example: dict[str, Any], tokenizer, system_prompt: str) -> str:
    """Lo que precede a la respuesta: system y user más el inicio del turno del asistente.

    Es lo mismo que recibe el modelo al generar (`infer.generate_with_loaded`).
    """
    return _render(tokenizer, _prompt_messages(example, system_prompt), add_generation_prompt=True)


def common_prefix_length(first: list[int], second: list[int]) -> int:
    """Cuántos ids iniciales comparten dos secuencias (dónde acaba el prompt)."""
    length = 0
    for left, right in zip(first, second, strict=False):
        if left != right:
            break
        length += 1
    return length


def tokenize_dataset(ds: Dataset, tokenizer, *, system_prompt: str, max_seq_length: int) -> Dataset:
    """Tokeniza con la pérdida solo sobre la respuesta.

    Las etiquetas del prompt (system, pregunta y cabecera del turno del asistente) van a
    -100. Antes la pérdida cubría la secuencia entera: el system prompt y la instrucción,
    idénticos en todas las filas, se llevaban buena parte del gradiente y de la
    `eval_loss`, que bajaba por aprenderse el prompt fijo y no la política. La frontera
    se busca comparando ids del prompt suelto y de la conversación completa, sin suponer
    que la plantilla los tokeniza como prefijo literal.

    Las etiquetas se rellenan con -100 en el colador (`make_collator`), no con el id de
    relleno: con `pad_token = eos_token` el colador de lenguaje enmascaraba también el EOS
    que cierra cada respuesta y el modelo no aprendía a parar.
    """

    def to_texts(example):
        return {
            "prompt_text": build_prompt_text(example, tokenizer, system_prompt),
            "text": build_chat_text(example, tokenizer, system_prompt),
        }

    def tok(batch):
        full = tokenizer(batch["text"], truncation=True, max_length=max_seq_length)
        prompts = tokenizer(batch["prompt_text"], truncation=True, max_length=max_seq_length)
        labels = []
        for ids, prompt_ids in zip(full["input_ids"], prompts["input_ids"], strict=True):
            masked = common_prefix_length(list(ids), list(prompt_ids))
            labels.append([IGNORE_INDEX] * masked + list(ids[masked:]))
        return {"input_ids": full["input_ids"], "attention_mask": full["attention_mask"], "labels": labels}

    text_ds = ds.map(to_texts, remove_columns=[])
    tokenized = text_ds.map(tok, batched=True, remove_columns=text_ds.column_names)
    # Un prompt que ya llena max_seq_length no deja ningún token de respuesta: sin nada que
    # puntuar no enseña nada, y un lote solo con etiquetas -100 da una pérdida sin sentido.
    return tokenized.filter(lambda row: any(label != IGNORE_INDEX for label in row["labels"]))


def make_collator(tokenizer, *, return_tensors: str = "pt"):
    """Rellena input_ids/attention_mask con el tokenizador y las etiquetas con -100."""
    from transformers import DataCollatorForSeq2Seq

    return DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        label_pad_token_id=IGNORE_INDEX,
        pad_to_multiple_of=8,
        return_tensors=return_tensors,
    )

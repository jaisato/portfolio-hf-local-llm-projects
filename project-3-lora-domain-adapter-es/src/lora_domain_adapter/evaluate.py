from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from lora_domain_adapter.config import load_config
from lora_domain_adapter.data import build_user_content, held_out_rows
from lora_domain_adapter.metrics import exact_match, rouge_l

cli = typer.Typer()
console = Console()


def select_eval_rows(cfg: dict, max_samples: int = 10) -> list[dict]:
    """Filas de evaluación, por este orden: `eval_file`/`test_file` explícito, el
    `eval.jsonl` que `train` deja en `output_dir`, o el mismo split que hizo el
    entrenamiento. Nunca la cola de `train_file`: `train_test_split` baraja, así que
    esas filas eran, casi todas, de entrenamiento y `make eval` medía sobre ellas."""
    eval_file = cfg.get("eval_file") or cfg.get("test_file")
    if eval_file:
        eval_path = Path(eval_file)
        if not eval_path.exists():
            raise FileNotFoundError(f"No existe eval_file: {eval_file}")
        return _read_jsonl_head(eval_path, max_samples)
    if cfg.get("output_dir"):
        saved = Path(cfg["output_dir"]) / "eval.jsonl"
        if saved.exists():
            return _read_jsonl_head(saved, max_samples)
    return held_out_rows(cfg)[:max_samples]


def _read_jsonl_head(path: Path, max_samples: int) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        # Las líneas en blanco (p. ej. la final) no son filas: json.loads("") fallaba.
        rows = (json.loads(line) for line in f if line.strip())
        return [row for _, row in zip(range(max_samples), rows, strict=False)]


@cli.command()
def main(config: str = typer.Option(..., "--config", "-c"), max_samples: int = 10) -> None:
    from lora_domain_adapter.infer import generate_with_loaded, load_generation_pipeline

    cfg = load_config(config)
    rows = select_eval_rows(cfg, max_samples=max_samples)
    tokenizer, model = load_generation_pipeline(cfg)

    table = Table(title="Evaluación LoRA")
    table.add_column("Prompt")
    table.add_column("ROUGE-L")
    table.add_column("EM")

    rouge_values = []
    em_values = []
    for row in rows:
        # El mismo turno user que en el entrenamiento (data.build_user_content).
        # Aquí se unía el contexto con un simple salto de línea, sin la cabecera
        # "Contexto del cliente:", así que se evaluaba otro formato de prompt.
        prompt = build_user_content(row)
        pred = generate_with_loaded(cfg, prompt, tokenizer, model)
        ref = row["output"]
        r = rouge_l(pred, ref)
        em = exact_match(pred, ref)
        rouge_values.append(r)
        em_values.append(em)
        table.add_row(prompt[:50] + "…", f"{r:.3f}", f"{em:.1f}")

    console.print(table)
    console.print(
        {
            "rouge_l_avg": sum(rouge_values) / max(1, len(rouge_values)),
            "exact_match_avg": sum(em_values) / max(1, len(em_values)),
        }
    )

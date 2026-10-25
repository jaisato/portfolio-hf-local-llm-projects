from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from lora_domain_adapter.config import load_config
from lora_domain_adapter.metrics import exact_match, rouge_l

cli = typer.Typer()
console = Console()


def select_eval_rows(cfg: dict, max_samples: int = 10) -> list[dict]:
    eval_file = cfg.get("eval_file") or cfg.get("test_file")
    if eval_file:
        eval_path = Path(eval_file)
        if not eval_path.exists():
            raise FileNotFoundError(f"No existe eval_file: {eval_file}")
        with eval_path.open(encoding="utf-8") as f:
            return [json.loads(line) for _, line in zip(range(max_samples), f, strict=False)]
    with Path(cfg["train_file"]).open(encoding="utf-8") as f:
        all_rows = [json.loads(line) for line in f if line.strip()]
    if len(all_rows) > max_samples:
        return all_rows[-max_samples:]
    return all_rows[:max_samples]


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
        prompt = row["instruction"] + ("\n" + row.get("input", "") if row.get("input") else "")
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

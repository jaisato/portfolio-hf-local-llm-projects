from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from lora_domain_adapter.config import load_config
from lora_domain_adapter.infer import generate
from lora_domain_adapter.metrics import exact_match, rouge_l

cli = typer.Typer()
console = Console()


@cli.command()
def main(config: str = typer.Option(..., "--config", "-c"), max_samples: int = 10) -> None:
    cfg = load_config(config)
    rows = []
    with Path(cfg["train_file"]).open(encoding="utf-8") as f:
        for line in f:
            if len(rows) >= max_samples:
                break
            rows.append(json.loads(line))

    table = Table(title="Evaluación LoRA")
    table.add_column("Prompt")
    table.add_column("ROUGE-L")
    table.add_column("EM")

    rouge_values = []
    em_values = []
    for row in rows:
        prompt = row["instruction"] + ("\n" + row.get("input", "") if row.get("input") else "")
        pred = generate(cfg, prompt)
        ref = row["output"]
        r = rouge_l(pred, ref)
        em = exact_match(pred, ref)
        rouge_values.append(r)
        em_values.append(em)
        table.add_row(prompt[:50] + "…", f"{r:.3f}", f"{em:.1f}")

    console.print(table)
    console.print({"rouge_l_avg": sum(rouge_values) / len(rouge_values), "exact_match_avg": sum(em_values) / len(em_values)})

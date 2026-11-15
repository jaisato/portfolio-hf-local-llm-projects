from __future__ import annotations

import inspect
from pathlib import Path

import torch
import typer
from transformers import Trainer, TrainingArguments, set_seed

from lora_domain_adapter.compat import quantize_4bit, warmup_argument
from lora_domain_adapter.config import load_config
from lora_domain_adapter.data import (
    load_jsonl_dataset,
    make_collator,
    split_train_eval,
    tokenize_dataset,
    write_jsonl,
)
from lora_domain_adapter.model_utils import attach_lora, load_base_model, load_tokenizer

cli = typer.Typer()


@cli.command()
def main(config: str = typer.Option(..., "--config", "-c")) -> None:
    cfg = load_config(config)
    set_seed(int(cfg.get("seed", 42)))

    output_dir = Path(cfg["output_dir"])
    adapter_dir = output_dir / "adapter"
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(cfg["model_name"])
    dataset = load_jsonl_dataset(cfg["train_file"])
    # Sin preguntas compartidas entre train y eval (ver split_train_eval).
    train_rows, eval_rows = split_train_eval(
        dataset, test_size=float(cfg.get("test_size", 0.1)), seed=int(cfg.get("seed", 42))
    )
    print(f"Split: {len(train_rows)} filas de train y {len(eval_rows)} preguntas distintas de eval")
    # El tramo retenido se guarda para que `evaluate` mida sobre él y no sobre filas de
    # entrenamiento (el reparto baraja: la cola del fichero no era el tramo retenido).
    write_jsonl(eval_rows, output_dir / "eval.jsonl")

    tokenized_train = tokenize_dataset(
        train_rows, tokenizer, system_prompt=cfg["system_prompt"], max_seq_length=int(cfg["max_seq_length"])
    )
    tokenized_eval = tokenize_dataset(
        eval_rows, tokenizer, system_prompt=cfg["system_prompt"], max_seq_length=int(cfg["max_seq_length"])
    )

    # Una sola decisión para cargar en 4 bits, preparar el modelo y elegir optimizador.
    quantized = quantize_4bit(cfg, cuda_available=torch.cuda.is_available())
    model = load_base_model(cfg["model_name"], load_in_4bit=quantized)
    model = attach_lora(model, cfg, quantized=quantized)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=float(cfg["num_train_epochs"]),
        per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
        learning_rate=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
        **warmup_argument(float(cfg["warmup_ratio"]), inspect.signature(TrainingArguments).parameters),
        logging_steps=int(cfg["logging_steps"]),
        save_steps=int(cfg["save_steps"]),
        eval_steps=int(cfg["eval_steps"]),
        eval_strategy="steps",
        save_strategy="steps",
        fp16=bool(cfg.get("fp16", torch.cuda.is_available())),
        bf16=bool(cfg.get("bf16", False)),
        report_to=[],
        remove_unused_columns=False,
        optim="paged_adamw_8bit" if quantized else "adamw_torch",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=make_collator(tokenizer),
    )
    trainer.train()
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    Path(adapter_dir / "training_config.yaml").write_text(Path(config).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Adapter guardado en {adapter_dir}")


if __name__ == "__main__":
    cli()

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
import typer
from peft import PeftModel

from lora_domain_adapter.config import load_config
from lora_domain_adapter.model_utils import load_base_model, load_tokenizer

cli = typer.Typer()


def load_generation_pipeline(cfg: dict, adapter_path: str | None = None) -> tuple[Any, Any]:
    """Tokenizer y modelo base con el adapter, si lo hay.

    Un `adapter_path` que no existe era un modelo base en silencio: `--adapter-path`
    con una errata generaba con el base y la respuesta no decía nada. Ahora falla, antes
    de cargar el modelo. Sin `adapter_path` se usa `<output_dir>/adapter`; si aún no se
    ha entrenado se sigue generando con el base (sirve de comparación), pero avisando:
    `make eval` medía el base como si fuera el LoRA.
    """
    adapter = Path(adapter_path) if adapter_path else Path(cfg["output_dir"]) / "adapter"
    if adapter_path and not adapter.exists():
        raise FileNotFoundError(f"No existe el adapter: {adapter}")
    tokenizer = load_tokenizer(cfg["model_name"])
    model = load_base_model(cfg["model_name"], load_in_4bit=bool(cfg.get("load_in_4bit", True)))
    if adapter.exists():
        model = PeftModel.from_pretrained(model, str(adapter))
    else:
        print(
            f"Aviso: no hay adapter en {adapter}; se genera con el modelo base {cfg['model_name']} sin LoRA.",
            file=sys.stderr,
        )
    return tokenizer, model


def generate_with_loaded(cfg: dict, prompt: str, tokenizer: Any, model: Any) -> str:
    messages = [
        {"role": "system", "content": cfg["system_prompt"]},
        {"role": "user", "content": prompt},
    ]
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=220,
            do_sample=True,
            temperature=0.3,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(
        output[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True
    ).strip()


def generate(cfg: dict, prompt: str, adapter_path: str | None = None) -> str:
    tokenizer, model = load_generation_pipeline(cfg, adapter_path)
    return generate_with_loaded(cfg, prompt, tokenizer, model)


@cli.command()
def main(
    config: str = typer.Option(..., "--config", "-c"),
    prompt: str = typer.Option(..., "--prompt", "-p"),
    adapter_path: str | None = None,
) -> None:
    print(generate(load_config(config), prompt, adapter_path))


if __name__ == "__main__":
    cli()

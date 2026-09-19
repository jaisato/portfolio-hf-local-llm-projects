from __future__ import annotations

from pathlib import Path

import torch
import typer
from peft import PeftModel

from lora_domain_adapter.config import load_config
from lora_domain_adapter.model_utils import load_base_model, load_tokenizer

cli = typer.Typer()


def generate(cfg: dict, prompt: str, adapter_path: str | None = None) -> str:
    tokenizer = load_tokenizer(cfg["model_name"])
    model = load_base_model(cfg["model_name"], load_in_4bit=bool(cfg.get("load_in_4bit", True)))
    adapter = adapter_path or str(Path(cfg["output_dir"]) / "adapter")
    if Path(adapter).exists():
        model = PeftModel.from_pretrained(model, adapter)
    messages = [
        {"role": "system", "content": cfg["system_prompt"]},
        {"role": "user", "content": prompt},
    ]
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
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
    return tokenizer.decode(output[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True).strip()


@cli.command()
def main(
    config: str = typer.Option(..., "--config", "-c"),
    prompt: str = typer.Option(..., "--prompt", "-p"),
    adapter_path: str | None = None,
) -> None:
    print(generate(load_config(config), prompt, adapter_path))


if __name__ == "__main__":
    cli()

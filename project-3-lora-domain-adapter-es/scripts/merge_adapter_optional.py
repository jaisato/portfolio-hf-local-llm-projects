from __future__ import annotations

import argparse
from pathlib import Path

from peft import PeftModel

from lora_domain_adapter.model_utils import load_base_model, load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Opcional: fusiona adapter LoRA con el modelo base")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    model = load_base_model(args.base_model, load_in_4bit=False)
    model = PeftModel.from_pretrained(model, args.adapter_path)
    merged = model.merge_and_unload()
    out = Path(args.output_path)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    load_tokenizer(args.base_model).save_pretrained(out)
    print(f"Modelo fusionado guardado en {out}")


if __name__ == "__main__":
    main()

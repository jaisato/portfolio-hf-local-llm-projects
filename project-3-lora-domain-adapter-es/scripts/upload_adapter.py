from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]

# `trainer.save_model` deja en la carpeta del adaptador `training_args.bin`, el
# pickle completo de TrainingArguments (con `hub_token` dentro si se pasó), y
# una carpeta reutilizada puede traer estados del optimizador o checkpoints:
# nada de eso sirve para inferencia y no debe acabar en un repo del Hub.
IGNORE_PATTERNS = [
    "training_args.bin",
    "optimizer.pt",
    "scheduler.pt",
    "scaler.pt",
    "rng_state*",
    "checkpoint-*",
    "checkpoint-*/**",
    ".env",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--private", default="true", choices=["true", "false"])
    args = parser.parse_args()

    adapter = Path(args.adapter_path)
    if not adapter.exists():
        raise SystemExit(f"No existe adapter-path: {adapter}")
    readme = adapter / "README.md"
    if not readme.exists():
        shutil.copy2(ROOT / "model_card" / "README.md", readme)

    private = args.private == "true"
    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=private, exist_ok=True)
    # create_repo(exist_ok=True) no toca la visibilidad de un repo que ya existe: con
    # --private true sobre uno público se publicaba en él sin ningún aviso.
    api.update_repo_settings(repo_id=args.repo_id, repo_type="model", private=private)
    # Puede acabar de cambiarla en un repo que ya existía: que se vea antes de subir.
    print(f"Visibilidad de {args.repo_id}: {'privado' if private else 'público'}")
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(adapter),
        ignore_patterns=IGNORE_PATTERNS,
    )
    print(f"Adapter subido a {args.repo_id}")


if __name__ == "__main__":
    main()

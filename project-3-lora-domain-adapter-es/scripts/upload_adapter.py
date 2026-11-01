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

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private == "true", exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(adapter),
        ignore_patterns=IGNORE_PATTERNS,
    )
    print(f"Adapter subido a {args.repo_id}")


if __name__ == "__main__":
    main()

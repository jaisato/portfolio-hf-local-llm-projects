from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]

SPACE_README = """---
title: Secure RAG HF Qdrant
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Secure RAG HF Qdrant

Demo Docker Space del proyecto Secure RAG. En Hugging Face Spaces se usa Qdrant local mode dentro del contenedor.
"""

SPACE_DOCKERFILE = """FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1 \\
    PIP_NO_CACHE_DIR=1 \\
    QDRANT_MODE=local \\
    QDRANT_LOCAL_PATH=/data/qdrant \\
    API_PORT=7860 \\
    ALLOW_REMOTE_MODELS=true
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl git && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY app ./app
COPY scripts ./scripts
COPY data ./data
RUN pip install -U pip && pip install -e .
RUN mkdir -p /data/qdrant && useradd -m -u 10001 appuser && chown -R appuser:appuser /app /data
USER appuser
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
"""


def stage_space() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="secure-rag-space-"))
    for name in ["app", "scripts", "data"]:
        shutil.copytree(ROOT / name, tmp / name)
    shutil.copy2(ROOT / "pyproject.toml", tmp / "pyproject.toml")
    shutil.copy2(ROOT / "README.md", tmp / "PROJECT_README.md")
    (tmp / "README.md").write_text(SPACE_README, encoding="utf-8")
    (tmp / "Dockerfile").write_text(SPACE_DOCKERFILE, encoding="utf-8")
    return tmp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="usuario/nombre-space")
    parser.add_argument("--private", default="true", choices=["true", "false"])
    args = parser.parse_args()

    private = args.private == "true"
    api = HfApi()
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="space",
        space_sdk="docker",
        private=private,
        exist_ok=True,
    )
    # create_repo(exist_ok=True) no toca la visibilidad de un repo que ya existe: con
    # --private true sobre uno público se publicaba en él sin ningún aviso.
    api.update_repo_settings(repo_id=args.repo_id, repo_type="space", private=private)
    # Puede acabar de cambiarla en un repo que ya existía: que se vea antes de subir.
    print(f"Visibilidad de {args.repo_id}: {'privado' if private else 'público'}")
    staged = stage_space()
    api.upload_folder(repo_id=args.repo_id, repo_type="space", folder_path=str(staged))
    print(f"Subido Space: {args.repo_id}")


if __name__ == "__main__":
    main()

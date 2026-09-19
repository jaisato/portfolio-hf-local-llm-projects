from __future__ import annotations

import os

from huggingface_hub import snapshot_download

from app.settings import get_settings


def main() -> None:
    settings = get_settings()
    if settings.hf_home:
        os.environ["HF_HOME"] = settings.hf_home
    if settings.hf_cache_dir:
        os.environ.setdefault("HF_HUB_CACHE", settings.hf_cache_dir)
    token = settings.hf_token or os.getenv("HF_TOKEN") or None
    for model_id in [settings.embedding_model, settings.llm_model]:
        print(f"Descargando {model_id}...")
        snapshot_download(repo_id=model_id, token=token, local_files_only=False)
    print("Modelos descargados en HF_HOME/cache.")


if __name__ == "__main__":
    main()

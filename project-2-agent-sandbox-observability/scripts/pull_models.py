from __future__ import annotations

import os

from huggingface_hub import snapshot_download

from app.config import get_settings


def main() -> None:
    settings = get_settings()
    if settings.hf_home:
        os.environ["HF_HOME"] = settings.hf_home
    token = settings.hf_token or os.getenv("HF_TOKEN") or None
    for model_id in [settings.planner_model, "nlptown/bert-base-multilingual-uncased-sentiment"]:
        print(f"Descargando {model_id}...")
        snapshot_download(repo_id=model_id, token=token, local_files_only=False)
    print("Modelos descargados.")


if __name__ == "__main__":
    main()

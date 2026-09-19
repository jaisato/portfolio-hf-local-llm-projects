from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


def load_config(path: str | Path) -> dict[str, Any]:
    load_dotenv()
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))

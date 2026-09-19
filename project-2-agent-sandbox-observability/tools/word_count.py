from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    text = " ".join(sys.argv[1:]).strip()
    if not text and Path("/work/input.txt").exists():
        text = Path("/work/input.txt").read_text(encoding="utf-8")
    words = [w for w in text.split() if w.strip()]
    print(json.dumps({"words": len(words), "chars": len(text)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

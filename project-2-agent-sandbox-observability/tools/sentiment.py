from __future__ import annotations

import json
import sys

from transformers import pipeline

MODEL_ID = "nlptown/bert-base-multilingual-uncased-sentiment"


def main() -> None:
    text = " ".join(sys.argv[1:]).strip()
    if not text:
        raise SystemExit("Falta texto")
    clf = pipeline("sentiment-analysis", model=MODEL_ID)
    result = clf(text[:2000])[0]
    print(json.dumps({"model": MODEL_ID, "result": result}, ensure_ascii=False))


if __name__ == "__main__":
    main()

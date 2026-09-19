from __future__ import annotations

import json
import sys


def main() -> None:
    text = " ".join(sys.argv[1:])
    print(json.dumps({"echo": text[:2000]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

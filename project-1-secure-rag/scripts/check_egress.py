from __future__ import annotations

import socket
import sys

TARGETS = [("1.1.1.1", 443), ("huggingface.co", 443)]


def can_connect(host: str, port: int, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def main() -> None:
    leaked = []
    for host, port in TARGETS:
        if can_connect(host, port):
            leaked.append(f"{host}:{port}")
    if leaked:
        print("ERROR: egress abierto hacia:", ", ".join(leaked))
        sys.exit(1)
    print("OK: egress bloqueado para targets externos de prueba")


if __name__ == "__main__":
    main()

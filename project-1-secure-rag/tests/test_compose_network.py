"""Red de docker-compose.yml: puertos alcanzables desde el host y API sin salida a Internet.

Docker no publica los puertos de un contenedor que solo está en redes `internal: true`.
Los cuatro servicios declaraban sus puertos estando solo en `rag_internal`, así que
ninguno respondía en 127.0.0.1 (comprobado con Docker 29: conexión rechazada) y el
arranque rápido del README (`make up`, `make ingest`, `make ask`) fallaba entero.
"""

from pathlib import Path

import yaml

COMPOSE = Path(__file__).resolve().parents[1] / "docker-compose.yml"


def _compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def _internal_networks(compose: dict) -> set[str]:
    return {name for name, cfg in compose["networks"].items() if (cfg or {}).get("internal")}


def test_quien_publica_puertos_esta_en_una_red_no_interna():
    compose = _compose()
    internal = _internal_networks(compose)
    for name, service in compose["services"].items():
        if service.get("ports"):
            assert set(service["networks"]) - internal, f"{name} publica puertos solo desde redes internas"


def test_la_api_sigue_sin_salida_a_internet():
    # Lo que comprueba `make security-egress` dentro del contenedor.
    compose = _compose()
    assert set(compose["services"]["api"]["networks"]) <= _internal_networks(compose)


def test_los_puertos_del_readme_se_publican_solo_en_loopback():
    ports = [port for service in _compose()["services"].values() for port in service.get("ports", [])]
    published = {port.rsplit(":", 1)[1] for port in ports}
    assert published == {"8000", "6333", "9090", "3000"}
    assert all(port.startswith("127.0.0.1:") for port in ports)


def test_la_pasarela_reenvia_cada_puerto_a_su_servicio():
    conf = (COMPOSE.parent / "configs" / "gateway" / "nginx.conf").read_text(encoding="utf-8")
    for upstream in ("api:8000", "qdrant:6333", "prometheus:9090", "grafana:3000"):
        assert f"listen {upstream.split(':')[1]};" in conf
        assert f"set $upstream {upstream};" in conf

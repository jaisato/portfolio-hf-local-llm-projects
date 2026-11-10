from __future__ import annotations

import re
import time
from pathlib import Path

import docker
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import ReadTimeout

from app.models import Plan, RunResult
from app.sandbox.policy import ContainerPolicy, resolve_work_dir
from app.skill_registry import Skill

# Tope de procesos por contenedor: sin él, una herramienta podía agotar los
# PID del host con un fork bomb pese a los límites de CPU y memoria.
PIDS_LIMIT = 128

# Tope de la salida de una herramienta. `container.logs()` devolvía todo de una
# vez, así que una herramienta que escribiera sin parar llenaba la memoria de
# la API (y el log json-file del daemon, en el disco del host, hasta el
# timeout). El daemon guarda como mucho LOG_MAX_SIZE y aquí se recorta a
# MAX_OUTPUT_CHARS lo que vuelve en la respuesta.
LOG_MAX_SIZE = "1m"
MAX_OUTPUT_CHARS = 64_000
TRUNCATED_NOTICE = "\n[... salida recortada ...]"


# Código de salida de una herramienta que no termina a tiempo (el de `timeout(1)`).
TIMEOUT_EXIT_CODE = 124


def truncate_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Los primeros `limit` caracteres de `text`, con un aviso si sobraba."""
    if len(text) <= limit:
        return text
    return text[:limit] + TRUNCATED_NOTICE


def is_wait_timeout(exc: Exception) -> bool:
    """Si `container.wait(timeout=...)` ha vencido su plazo, y no fallado por otra cosa.

    docker-py documenta `ReadTimeout`; con algunas combinaciones de requests/urllib3 el
    mismo plazo vencido llega como `ConnectionError("... Read timed out.")`.
    """
    if isinstance(exc, ReadTimeout):
        return True
    return isinstance(exc, RequestsConnectionError) and "timed out" in str(exc).lower()


class DockerSandboxRunner:
    def __init__(self, *, work_dir: str | Path = "work", policy: ContainerPolicy | None = None) -> None:
        self.client = docker.from_env()
        self.work_dir = resolve_work_dir(work_dir)
        self.policy = policy or ContainerPolicy()

    def render_command(self, skill: Skill, inputs: dict[str, str]) -> list[str]:
        values: dict[str, str] = {}
        for name, spec in skill.inputs.items():
            raw = str(inputs.get(name, spec.get("default", "")))
            max_len = int(spec.get("max_length", 2000))
            if len(raw) > max_len:
                raise ValueError(f"Input {name} excede max_length={max_len}")
            values[name] = raw

        if not values:
            return list(skill.command)
        # Una sola pasada: con `str.replace` encadenado, un valor que contenía
        # `{{otro_input}}` se volvía a expandir con el input siguiente. El patrón
        # se construye con los nombres declarados (escapados, los más largos
        # primero) para admitir nombres como `file-name` o `input.path`.
        names = sorted(values, key=len, reverse=True)
        placeholder = re.compile(r"\{\{(" + "|".join(re.escape(n) for n in names) + r")\}\}")

        def substitute(match: re.Match[str]) -> str:
            return values[match.group(1)]

        return [placeholder.sub(substitute, part) for part in skill.command]

    def run(self, skill: Skill, plan: Plan) -> RunResult:
        self.policy.validate(skill)
        command = self.render_command(skill, plan.inputs)
        timeout = int(skill.policy.get("timeout_seconds", 30))
        memory = str(skill.policy.get("memory", "512m")).lower()
        cpus = float(skill.policy.get("cpus", 1))
        started = time.perf_counter()
        container = None
        # Solo el plazo vencido es un resultado de la herramienta (exit 124). Cualquier otro
        # fallo -daemon caído, imagen ausente, error de la API de Docker- se propaga: antes
        # todo acababa en un RunResult con exit 124 y `stderr=str(exc)`, que devolvía al
        # cliente, en un 200, el socket del daemon, la URL de la API y el nombre de la imagen,
        # y lo presentaba como un timeout. POST /run lo convierte en un 500 genérico con el
        # detalle en el log, como el resto de errores internos.
        try:
            container = self.client.containers.run(
                image=skill.image,
                command=command,
                detach=True,
                network_disabled=True,
                read_only=True,
                pids_limit=PIDS_LIMIT,
                cap_drop=["ALL"],
                security_opt=["no-new-privileges:true"],
                user="1000:1000",
                mem_limit=memory,
                nano_cpus=int(cpus * 1_000_000_000),
                working_dir="/work",
                volumes={str(self.work_dir): {"bind": "/work", "mode": "rw"}},
                tmpfs={"/tmp": "rw,noexec,nosuid,size=64m"},
                log_config=docker.types.LogConfig(
                    type=docker.types.LogConfig.types.JSON,
                    config={"max-size": LOG_MAX_SIZE, "max-file": "1"},
                ),
            )
            try:
                result = container.wait(timeout=timeout)
            except (ReadTimeout, RequestsConnectionError) as exc:
                if not is_wait_timeout(exc):
                    raise
                # El contenedor sigue en marcha: el `finally` lo mata y lo borra.
                exit_code = TIMEOUT_EXIT_CODE
                stdout = ""
                stderr = f"La herramienta superó el tiempo máximo de {timeout} s y se ha detenido."
            else:
                logs = truncate_output(container.logs(stdout=True, stderr=True).decode("utf-8", errors="replace"))
                exit_code = int(result.get("StatusCode", 1))
                stdout = logs if exit_code == 0 else ""
                stderr = "" if exit_code == 0 else logs
        finally:
            if container is not None:
                try:
                    container.remove(force=True)
                except Exception:
                    pass
        return RunResult(
            plan=plan,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=time.perf_counter() - started,
            backend="docker",
        )


class MockSandboxRunner:
    def run(self, skill: Skill, plan: Plan) -> RunResult:
        started = time.perf_counter()
        return RunResult(
            plan=plan,
            exit_code=0,
            stdout=f"MOCK: ejecutaría {skill.name} con inputs={plan.inputs}",
            stderr="",
            duration_seconds=time.perf_counter() - started,
            backend="mock",
        )

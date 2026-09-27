from __future__ import annotations

import math

from dataclasses import dataclass, field
from pathlib import Path

from app.skill_registry import Skill


@dataclass(frozen=True)
class ContainerPolicy:
    allowed_images: set[str] = field(default_factory=lambda: {"agent-hf-runtime:local"})
    max_timeout_seconds: int = 120
    max_cpus: float = 4.0
    max_memory_values: set[str] = field(default_factory=lambda: {"256m", "512m", "1g", "2g", "4g"})

    def validate(self, skill: Skill) -> None:
        if skill.image not in self.allowed_images:
            raise ValueError(f"Imagen no permitida: {skill.image}")
        if not skill.command or any(not isinstance(part, str) for part in skill.command):
            raise ValueError("command debe ser lista de strings")
        if any(Path(part).name in {"sh", "bash", "dash", "zsh", "ksh", "-c"} for part in skill.command):
            raise ValueError("No se permite shell implícita en skills")
        policy = skill.policy
        if policy.get("network", "none") != "none":
            raise ValueError("La red debe estar desactivada por defecto")
        timeout = int(policy.get("timeout_seconds", 30))
        if timeout <= 0 or timeout > self.max_timeout_seconds:
            raise ValueError("timeout debe ser positivo y no superar el máximo")
        cpus = float(policy.get("cpus", 1))
        if not math.isfinite(cpus) or not 0 < cpus <= self.max_cpus:
            raise ValueError("cpus debe ser positivo, finito y no superar el máximo")
        memory = str(policy.get("memory", "512m")).lower()
        if memory not in self.max_memory_values:
            raise ValueError(f"memory no permitida: {memory}")
        # El runner siempre monta el rootfs en sólo lectura y trabaja en /work;
        # una skill que pida otra cosa se rechaza en vez de ignorarse en silencio.
        if policy.get("read_only_rootfs", True) is not True:
            raise ValueError("read_only_rootfs debe ser true")
        if policy.get("workdir", "/work") != "/work":
            raise ValueError("workdir debe ser /work")


def resolve_work_dir(work_dir: str | Path) -> Path:
    path = Path(work_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path

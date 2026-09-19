from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    image: str
    command: list[str]
    inputs: dict[str, dict[str, Any]]
    policy: dict[str, Any]


class SkillRegistry:
    def __init__(self, skills_dir: str | Path) -> None:
        self.skills_dir = Path(skills_dir)
        self._skills = self._load()

    def _load(self) -> dict[str, Skill]:
        skills: dict[str, Skill] = {}
        for path in sorted(self.skills_dir.glob("*.yml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            skill = Skill(
                name=data["name"],
                description=data.get("description", ""),
                image=data["image"],
                command=list(data["command"]),
                inputs=data.get("inputs", {}),
                policy=data.get("policy", {}),
            )
            skills[skill.name] = skill
        return skills

    def list(self) -> list[Skill]:
        return list(self._skills.values())

    def get(self, name: str) -> Skill:
        if name not in self._skills:
            raise KeyError(f"Skill no encontrada: {name}")
        return self._skills[name]

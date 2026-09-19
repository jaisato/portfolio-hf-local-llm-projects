from __future__ import annotations

from app.config import Settings
from app.models import RunResult
from app.planner import HFPlanner, RulePlanner
from app.sandbox.docker_runner import DockerSandboxRunner, MockSandboxRunner
from app.skill_registry import SkillRegistry
from app.telemetry import span


class Agent:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.registry = SkillRegistry(settings.skills_dir)
        if settings.planner_backend == "hf":
            self.planner = HFPlanner(
                settings.planner_model,
                local_files_only=not settings.allow_remote_models,
                enable_4bit=settings.enable_4bit,
            )
        else:
            self.planner = RulePlanner()
        if settings.sandbox_backend == "mock":
            self.runner = MockSandboxRunner()
        else:
            self.runner = DockerSandboxRunner(work_dir=settings.work_dir)

    def run(self, task: str, inputs: dict[str, str] | None = None) -> RunResult:
        with span("agent.plan", task_length=len(task)):
            plan = self.planner.plan(task, self.registry.list(), explicit_inputs=inputs or {})
        skill = self.registry.get(plan.skill_name)
        with span("agent.run_skill", skill_name=skill.name, image=skill.image):
            return self.runner.run(skill, plan)

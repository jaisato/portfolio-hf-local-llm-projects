import os

import pytest

from app.models import Plan
from app.sandbox.docker_runner import DockerSandboxRunner
from app.skill_registry import SkillRegistry


@pytest.mark.skipif(os.getenv("DOCKER_INTEGRATION") != "1", reason="requiere Docker e imagen agent-hf-runtime:local")
def test_docker_runner_word_count() -> None:
    skill = SkillRegistry("skills").get("word_count")
    result = DockerSandboxRunner(work_dir="work").run(skill, Plan(skill_name="word_count", inputs={"text": "uno dos tres"}))
    assert result.exit_code == 0
    assert "3" in result.stdout

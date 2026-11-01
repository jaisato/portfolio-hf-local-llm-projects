from unittest.mock import MagicMock

import pytest

from app.models import Plan
from app.sandbox import docker_runner
from app.skill_registry import SkillRegistry


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch, tmp_path):
    client = MagicMock()
    monkeypatch.setattr(docker_runner.docker, "from_env", lambda: client)
    return docker_runner.DockerSandboxRunner(work_dir=tmp_path), client


def test_output_is_truncated_and_daemon_logs_are_capped(runner) -> None:
    sandbox, client = runner
    container = client.containers.run.return_value
    container.wait.return_value = {"StatusCode": 0}
    container.logs.return_value = b"x" * (docker_runner.MAX_OUTPUT_CHARS + 10)

    skill = SkillRegistry("skills").get("word_count")
    result = sandbox.run(skill, Plan(skill_name="word_count", inputs={"text": "uno"}))

    assert result.exit_code == 0
    assert len(result.stdout) == docker_runner.MAX_OUTPUT_CHARS + len(docker_runner.TRUNCATED_NOTICE)
    assert result.stdout.endswith(docker_runner.TRUNCATED_NOTICE)
    log_config = client.containers.run.call_args.kwargs["log_config"]
    assert log_config["Config"] == {"max-size": docker_runner.LOG_MAX_SIZE, "max-file": "1"}
    container.remove.assert_called_once_with(force=True)


def test_short_output_is_untouched() -> None:
    assert docker_runner.truncate_output("hola") == "hola"

from unittest.mock import MagicMock

import docker
import pytest
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import ReadTimeout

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


def _run_word_count(sandbox):
    skill = SkillRegistry("skills").get("word_count")
    return sandbox.run(skill, Plan(skill_name="word_count", inputs={"text": "uno"}))


@pytest.mark.parametrize(
    "exc",
    [
        ReadTimeout("UnixHTTPConnectionPool(host='localhost', port=None): Read timed out."),
        RequestsConnectionError("UnixHTTPConnectionPool(host='localhost', port=None): Read timed out. (read timeout=30)"),
    ],
)
def test_timeout_is_exit_124_without_internal_details(runner, exc) -> None:
    sandbox, client = runner
    container = client.containers.run.return_value
    container.wait.side_effect = exc

    result = _run_word_count(sandbox)

    assert result.exit_code == docker_runner.TIMEOUT_EXIT_CODE
    assert "tiempo máximo" in result.stderr
    assert "UnixHTTPConnectionPool" not in result.stderr
    container.remove.assert_called_once_with(force=True)


def test_docker_failures_propagate_instead_of_leaking_into_stderr(runner) -> None:
    sandbox, client = runner
    client.containers.run.side_effect = docker.errors.ImageNotFound("No such image: agent-hf-runtime:local")

    with pytest.raises(docker.errors.ImageNotFound):
        _run_word_count(sandbox)


def test_api_errors_while_waiting_propagate_and_still_remove_the_container(runner) -> None:
    sandbox, client = runner
    container = client.containers.run.return_value
    container.wait.side_effect = RequestsConnectionError("('Connection aborted.', FileNotFoundError(2, 'No such file or directory'))")

    with pytest.raises(RequestsConnectionError):
        _run_word_count(sandbox)
    container.remove.assert_called_once_with(force=True)

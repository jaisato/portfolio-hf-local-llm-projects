import pytest

from app.sandbox.policy import ContainerPolicy
from app.skill_registry import Skill


def test_rejects_unapproved_image() -> None:
    skill = Skill("bad", "", "alpine:latest", ["echo", "x"], {}, {"network": "none", "memory": "256m"})
    with pytest.raises(ValueError):
        ContainerPolicy().validate(skill)


def test_rejects_shell_command() -> None:
    skill = Skill("bad", "", "agent-hf-runtime:local", ["sh", "-c", "id"], {}, {"network": "none", "memory": "256m"})
    with pytest.raises(ValueError):
        ContainerPolicy().validate(skill)



@pytest.mark.parametrize("command", [["/bin/sh", "script"], ["/usr/bin/bash", "script"]])
def test_rejects_absolute_shell_paths(command):
    skill = Skill("bad", "", "agent-hf-runtime:local", command, {}, {})
    with pytest.raises(ValueError):
        ContainerPolicy().validate(skill)


@pytest.mark.parametrize("timeout", [0, -1, 121])
def test_rejects_invalid_timeout(timeout):
    skill = Skill("bad", "", "agent-hf-runtime:local", ["tool"], {}, {"timeout_seconds": timeout})
    with pytest.raises(ValueError):
        ContainerPolicy().validate(skill)


@pytest.mark.parametrize("cpus", [0, -1, float("nan"), float("inf"), 5])
def test_rejects_unbounded_cpu_settings(cpus):
    skill = Skill("bad", "", "agent-hf-runtime:local", ["tool"], {}, {"cpus": cpus})
    with pytest.raises(ValueError):
        ContainerPolicy().validate(skill)


@pytest.mark.parametrize("policy", [{"read_only_rootfs": False}, {"workdir": "/"}, {"workdir": "/etc"}])
def test_rejects_writable_rootfs_or_other_workdir(policy):
    skill = Skill("bad", "", "agent-hf-runtime:local", ["tool"], {}, policy)
    with pytest.raises(ValueError):
        ContainerPolicy().validate(skill)


def _runner():
    from app.sandbox.docker_runner import DockerSandboxRunner

    return DockerSandboxRunner.__new__(DockerSandboxRunner)


def test_render_command_does_not_expand_placeholders_inside_values():
    skill = Skill(
        "s", "", "agent-hf-runtime:local", ["tool", "{{a}}", "{{b}}"],
        {"a": {"max_length": 100}, "b": {"max_length": 100, "default": "B"}}, {},
    )
    assert _runner().render_command(skill, {"a": "{{b}}"}) == ["tool", "{{b}}", "B"]


def test_render_command_enforces_max_length():
    skill = Skill("s", "", "agent-hf-runtime:local", ["tool", "{{a}}"], {"a": {"max_length": 3}}, {})
    with pytest.raises(ValueError):
        _runner().render_command(skill, {"a": "abcd"})


def test_render_command_supports_non_word_input_names():
    skill = Skill(
        "s", "", "agent-hf-runtime:local", ["tool", "{{file-name}}", "--in={{input.path}}", "{{unknown}}"],
        {"file-name": {"max_length": 100}, "input.path": {"max_length": 100}}, {},
    )
    rendered = _runner().render_command(skill, {"file-name": "a.txt", "input.path": "{{file-name}}"})
    assert rendered == ["tool", "a.txt", "--in={{file-name}}", "{{unknown}}"]

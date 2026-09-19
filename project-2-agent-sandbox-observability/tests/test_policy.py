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

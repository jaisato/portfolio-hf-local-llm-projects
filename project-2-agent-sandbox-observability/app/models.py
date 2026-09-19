from pydantic import BaseModel, Field


class RunRequest(BaseModel):
    task: str = Field(min_length=2, max_length=4000)
    inputs: dict[str, str] = Field(default_factory=dict)


class Plan(BaseModel):
    skill_name: str
    inputs: dict[str, str] = Field(default_factory=dict)
    rationale: str = ""


class RunResult(BaseModel):
    plan: Plan
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float
    backend: str

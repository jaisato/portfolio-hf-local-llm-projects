from app.planner import RulePlanner
from app.skill_registry import SkillRegistry


def test_rule_planner_sentiment() -> None:
    plan = RulePlanner().plan("Analiza el sentimiento de: Me encanta", SkillRegistry("skills").list())
    assert plan.skill_name == "sentiment_es"
    assert "Me encanta" in plan.inputs["text"]


def _hf_planner():
    from app.planner import HFPlanner

    return HFPlanner("unused", local_files_only=True, enable_4bit=False)


def test_hf_planner_unknown_skill_falls_back_to_rules() -> None:
    skills = SkillRegistry("skills").list()
    plan = _hf_planner().plan_from_output(
        '{"skill_name": "rm_rf", "inputs": {}, "rationale": "x"}', "Cuenta palabras: hola mundo", skills
    )
    assert plan.skill_name == "word_count"


def test_hf_planner_keeps_explicit_inputs() -> None:
    skills = SkillRegistry("skills").list()
    plan = _hf_planner().plan_from_output(
        'Respuesta: {"skill_name": "safe_echo", "inputs": {"text": "del modelo"}}',
        "repite algo",
        skills,
        {"text": "del usuario"},
    )
    assert plan.skill_name == "safe_echo"
    assert plan.inputs == {"text": "del usuario"}

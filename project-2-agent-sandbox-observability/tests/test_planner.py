from app.planner import RulePlanner
from app.skill_registry import SkillRegistry


def test_rule_planner_sentiment() -> None:
    plan = RulePlanner().plan("Analiza el sentimiento de: Me encanta", SkillRegistry("skills").list())
    assert plan.skill_name == "sentiment_es"
    assert "Me encanta" in plan.inputs["text"]

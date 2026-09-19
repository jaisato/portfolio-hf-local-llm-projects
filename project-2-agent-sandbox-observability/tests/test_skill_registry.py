from app.skill_registry import SkillRegistry


def test_registry_loads_skills() -> None:
    registry = SkillRegistry("skills")
    names = {skill.name for skill in registry.list()}
    assert {"word_count", "sentiment_es", "safe_echo"}.issubset(names)

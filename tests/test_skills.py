"""Tests for skills catalog."""

from nexus.skills.catalog import SkillsCatalog, build_default_catalog


def test_catalog_registration() -> None:
    catalog = SkillsCatalog()
    catalog.register(
        "test_skill", "Test Skill", "A test skill",
        executor=lambda x: x * 2,
        category="test",
    )
    assert catalog.count == 1
    assert catalog.get("test_skill") is not None


def test_catalog_execute() -> None:
    catalog = SkillsCatalog()
    catalog.register(
        "double", "Double", "Doubles the input",
        executor=lambda x: x * 2,
    )
    result = catalog.execute("double", x=5)
    assert result == 10


def test_catalog_search() -> None:
    catalog = SkillsCatalog()
    catalog.register("a", "Alpha Analysis", "Analyze alpha", lambda: None, category="analysis")
    catalog.register("b", "Beta Strategy", "Beta strat", lambda: None, category="strategy")
    results = catalog.search(category="analysis")
    assert len(results) == 1
    assert results[0].skill_id == "a"


def test_catalog_enable_disable() -> None:
    catalog = SkillsCatalog()
    catalog.register("s1", "Skill 1", "Test", lambda: None)
    assert catalog.disable("s1") is True
    assert catalog.get("s1").enabled is False
    assert catalog.enable("s1") is True
    assert catalog.get("s1").enabled is True

"""Tests for prompt loader."""


import pytest

from app.utils.prompt_loader import PromptLoader, get_prompt_loader


def test_prompt_loader_initialization() -> None:
    """Test that prompt loader initializes correctly."""
    loader = PromptLoader()
    assert loader._prompts_dir.exists()
    assert loader._prompts_dir.name == "prompts"


def test_load_system_prompt() -> None:
    """Test loading system prompt."""
    loader = PromptLoader()
    prompt = loader.load_prompt("system_prompt")

    assert len(prompt) > 0
    assert "ИИ-агент" in prompt
    assert "Альфа Банк" in prompt or "X5 Tech" in prompt


def test_load_reflection_prompt() -> None:
    """Test loading reflection prompt."""
    loader = PromptLoader()
    prompt = loader.load_prompt("reflection_prompt")

    assert len(prompt) > 0
    assert "{response}" in prompt
    assert "{context}" in prompt


def test_format_prompt() -> None:
    """Test formatting prompt with variables."""
    loader = PromptLoader()
    formatted = loader.format_prompt(
        "reflection_prompt",
        response="Test response",
        context="Test context"
    )

    assert "Test response" in formatted
    assert "Test context" in formatted
    assert "{response}" not in formatted
    assert "{context}" not in formatted


def test_list_prompts() -> None:
    """Test listing available prompts."""
    loader = PromptLoader()
    prompts = loader.list_prompts()

    assert "system_prompt" in prompts
    assert "reflection_prompt" in prompts
    assert "README" not in prompts


def test_cache() -> None:
    """Test that caching works."""
    loader = PromptLoader()

    # First load
    prompt1 = loader.load_prompt("system_prompt")

    # Second load (should be from cache)
    prompt2 = loader.load_prompt("system_prompt")

    assert prompt1 == prompt2
    assert "system_prompt" in loader._cache


def test_reload_prompt() -> None:
    """Test reloading prompt bypasses cache."""
    loader = PromptLoader()

    # Load and cache
    loader.load_prompt("system_prompt")
    assert "system_prompt" in loader._cache

    # Reload
    loader.reload_prompt("system_prompt")

    # Should still be in cache after reload
    assert "system_prompt" in loader._cache


def test_clear_cache() -> None:
    """Test clearing cache."""
    loader = PromptLoader()

    # Load some prompts
    loader.load_prompt("system_prompt")
    loader.load_prompt("reflection_prompt")

    assert len(loader._cache) > 0

    # Clear cache
    loader.clear_cache()

    assert len(loader._cache) == 0


def test_get_global_instance() -> None:
    """Test getting global prompt loader instance."""
    loader1 = get_prompt_loader()
    loader2 = get_prompt_loader()

    # Should return the same instance
    assert loader1 is loader2


def test_nonexistent_prompt() -> None:
    """Test loading non-existent prompt raises error."""
    loader = PromptLoader()

    with pytest.raises(FileNotFoundError):
        loader.load_prompt("nonexistent_prompt")

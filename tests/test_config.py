"""Tests for configuration."""

from app.config import settings


def test_settings_loaded() -> None:
    """Test that settings are loaded correctly."""
    assert settings.api_host == "0.0.0.0"
    assert settings.api_port == 8000
    assert settings.qdrant_host == "localhost"
    assert settings.qdrant_port == 6333


def test_llm_urls() -> None:
    """Test LLM URLs are set correctly."""
    assert "airun.dmp.x5.ru" in settings.llm_base_url
    assert "airun.dmp.x5.ru" in settings.embedding_base_url

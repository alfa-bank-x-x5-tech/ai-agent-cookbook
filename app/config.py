"""Configuration settings for the application."""

from typing import Any

from pydantic_settings import BaseSettings


class AppSettings(BaseSettings):  # type: ignore[misc]
    APP_NAME: str = 'ai-agent-cookbook-chatbot'

    LOGGING: dict[str, Any] = {
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            'simple': {'format': '%(asctime)s [%(levelname)s] %(message)s'},
        },
        'handlers': {
            'console': {
                'class': 'logging.StreamHandler',
                'formatter': 'simple',
            },
            'file': {
                'class': 'logging.handlers.WatchedFileHandler',
                'formatter': 'simple',
                'filename': f'app/logs/{APP_NAME}.log',
            },
        },
        'root': {
            'handlers': ['console', 'file'],
            'level': 'DEBUG',
        },
    }


class Settings(AppSettings):
    """Application settings."""

    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False

    # LLM settings
    llm_base_url: str = "https://airun.dmp.x5.ru/x5-airun-large-prod/v1/"
    llm_api_key: str | None = None
    llm_model: str = "x5-airun-large-prod"

    # Embedding settings
    embedding_base_url: str = "https://airun.dmp.x5.ru/x5-airun-multilingual-e5-large-instruct/v1/"
    embedding_api_key: str | None = None
    embedding_model: str = "x5-airun-multilingual-e5-large-instruct"
    embedding_size: int = 1024

    # Qdrant settings
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection_name: str = "cookbook_documents"

    # Vector search settings
    vector_search_limit: int = 5
    similarity_threshold: float = 0.7

    # Agent settings
    max_iterations: int = 10
    temperature: float = 0.1

    class Config:
        """Pydantic config."""

        env_file = ".env"
        env_ignore_empty = True
        case_sensitive = False


# Global settings instance
settings = Settings()

"""Main FastAPI application."""
import logging.config

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.api.chat import router as chat_router
from app.config import settings


def create_app() -> FastAPI:
    """Create FastAPI application."""
    app = FastAPI(
        title="AI Agent Cookbook Chat Bot",
        description="Чат-бот для работы с кукбуком по ИИ-агентам",
        version="0.1.0",
        debug=settings.debug,
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(chat_router)

    @app.get("/")  # type: ignore[misc]
    async def root() -> RedirectResponse:
        """Redirect to chat interface."""
        return RedirectResponse(url="/api/chat/")

    @app.get("/health")  # type: ignore[misc]
    async def health_check() -> dict[str, str]:
        """Health check endpoint."""
        return {"status": "healthy", "version": "0.1.0"}

    @app.get("/info")  # type: ignore[misc]
    async def app_info() -> dict[str, str | list[str]]:
        """Application information."""
        return {
            "name": "AI Agent Cookbook Chat Bot",
            "version": "0.1.0",
            "description": "Чат-бот для работы с кукбуком по ИИ-агентам от Альфа Банк и X5 Tech",
            "features": [
                "Поиск информации в кукбуке",
                "Ответы на вопросы о методологии",
                "Векторный поиск с Qdrant",
                "LangGraph для управления диалогом",
            ],
        }

    return app


# Create app instance
app = create_app()


if __name__ == "__main__":
    logging.config.dictConfig(settings.LOGGING)

    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )

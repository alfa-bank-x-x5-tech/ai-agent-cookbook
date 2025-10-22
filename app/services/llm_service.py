"""LLM service for interacting with language models."""

from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_openai.embeddings import OpenAIEmbeddings

from app.config import settings


class LLMService:
    """Service for interacting with LLM and embedding models."""

    def __init__(self) -> None:
        """Initialize LLM service."""
        self._llm: BaseChatModel | None = None
        self._embeddings: OpenAIEmbeddings | None = None
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "LLMService":
        """Async context manager entry."""
        await self._initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit."""
        if self._client:
            await self._client.aclose()

    async def _initialize(self) -> None:
        """Initialize LLM and embeddings clients."""
        self._client = httpx.AsyncClient(timeout=30.0, verify=False)

        # Initialize LLM
        self._llm = ChatOpenAI(
            model=settings.llm_model,
            openai_api_base=settings.llm_base_url,
            openai_api_key=settings.llm_api_key or "dummy-key",
            temperature=settings.temperature,
            max_tokens=4000,
            http_async_client=self._client,
        )

        # Initialize embeddings
        self._embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_base=settings.embedding_base_url,
            openai_api_key=settings.embedding_api_key or "dummy-key",
            http_async_client=self._client,
        )

    async def generate_response(
        self,
        messages: list[BaseMessage],
        max_tokens: int | None = None,
    ) -> str:
        """Generate response from LLM."""
        if not self._llm:
            await self._initialize()

        if not self._llm:
            raise RuntimeError("LLM service not initialized")

        try:
            response = await self._llm.ainvoke(
                messages,
                config={"max_tokens": max_tokens or 1000}
            )
            return str(response.content)
        except Exception as e:
            raise RuntimeError(f"Failed to generate response: {e}") from e

    async def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for texts."""
        if not self._embeddings:
            await self._initialize()

        if not self._embeddings:
            raise RuntimeError("Embeddings service not initialized")

        try:
            embeddings = await self._embeddings.aembed_documents(texts)
            return list(embeddings)
        except Exception as e:
            raise RuntimeError(f"Failed to generate embeddings: {e}") from e

    async def generate_single_embedding(self, text: str) -> list[float]:
        """Generate embedding for a single text."""
        if not self._embeddings:
            await self._initialize()

        if not self._embeddings:
            raise RuntimeError("Embeddings service not initialized")

        try:
            embedding = await self._embeddings.aembed_query(text)
            return list(embedding)
        except Exception as e:
            raise RuntimeError(f"Failed to generate embedding: {e}") from e

    def create_system_message(self, content: str) -> SystemMessage:
        """Create a system message."""
        return SystemMessage(content=content)

    def create_human_message(self, content: str) -> HumanMessage:
        """Create a human message."""
        return HumanMessage(content=content)

    def create_ai_message(self, content: str) -> AIMessage:
        """Create an AI message."""
        return AIMessage(content=content)

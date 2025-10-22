"""Chat models for the application."""

from pydantic import BaseModel, Field


class Message(BaseModel):  # type: ignore[misc]
    """A single message in the conversation."""

    role: str = Field(..., description="Role of the message sender (user/assistant)")
    content: str = Field(..., description="Content of the message")


class ChatRequest(BaseModel):  # type: ignore[misc]
    """Request model for chat endpoint."""

    message: str = Field(..., description="User message", min_length=1, max_length=2000)
    conversation_id: str | None = Field(None, description="Conversation ID for context")
    max_tokens: int | None = Field(1000, description="Maximum tokens in response", ge=100, le=4000)


class ChatResponse(BaseModel):  # type: ignore[misc]
    """Response model for chat endpoint."""

    response: str = Field(..., description="Assistant response")
    conversation_id: str = Field(..., description="Conversation ID")
    sources: list[str] = Field(default_factory=list, description="Source documents used")
    confidence: float | None = Field(None, description="Confidence score", ge=0.0, le=1.0)

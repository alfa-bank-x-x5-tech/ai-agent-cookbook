"""Chat API endpoints."""

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.models.chat import ChatRequest, ChatResponse
from app.services.agent import ChatAgent

router = APIRouter(prefix="/api/chat", tags=["chat"])

# In-memory conversation storage (in production, use Redis or database)
conversations: dict[str, Any] = {}


async def get_agent() -> ChatAgent:
    """Get chat agent instance."""
    agent = ChatAgent()
    await agent.__aenter__()
    return agent


@router.post("/", response_model=ChatResponse)  # type: ignore[misc]
async def chat(
    request: ChatRequest,
    agent: ChatAgent = Depends(get_agent),
) -> ChatResponse:
    """Process a chat message."""
    try:
        # Get or create conversation
        conversation_id = request.conversation_id or str(uuid.uuid4())

        if conversation_id not in conversations:
            conversations[conversation_id] = {
                "history": [],
                "metadata": {},
            }

        conversation = conversations[conversation_id]

        # Process the message
        result = await agent.chat(
            message=request.message,
            conversation_history=conversation["history"],
        )

        # Update conversation history
        conversation["history"] = result["conversation_history"]

        return ChatResponse(
            response=result["response"],
            conversation_id=conversation_id,
            sources=result["sources"],
            confidence=0.9,  # Placeholder confidence score
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}") from None

    finally:
        if agent:
            await agent.__aexit__(None, None, None)


@router.get("/conversations/{conversation_id}")  # type: ignore[misc]
async def get_conversation(conversation_id: str) -> dict[str, Any]:
    """Get conversation history."""
    if conversation_id not in conversations:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return dict(conversations[conversation_id])


@router.delete("/conversations/{conversation_id}")  # type: ignore[misc]
async def delete_conversation(conversation_id: str) -> dict[str, str]:
    """Delete a conversation."""
    if conversation_id not in conversations:
        raise HTTPException(status_code=404, detail="Conversation not found")

    del conversations[conversation_id]
    return {"message": "Conversation deleted"}

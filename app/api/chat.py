"""Chat API endpoints."""

import json
import uuid
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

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
        import traceback
        print(traceback.format_exc())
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


@router.post("/stream")  # type: ignore[misc]
async def chat_stream(
    request: ChatRequest,
    agent: ChatAgent = Depends(get_agent),
) -> StreamingResponse:
    """Process a chat message with streaming response."""

    async def generate_stream() -> AsyncGenerator[str, None]:
        try:
            # Get or create conversation
            conversation_id = request.conversation_id or str(uuid.uuid4())

            if conversation_id not in conversations:
                conversations[conversation_id] = {
                    "history": [],
                    "metadata": {},
                }

            conversation = conversations[conversation_id]

            # Send initial metadata
            yield f"data: {json.dumps({'type': 'start', 'conversation_id': conversation_id})}\n\n"

            # Process the message with streaming
            full_response = ""
            sources = []

            async for chunk in agent.chat_stream(
                message=request.message,
                conversation_history=conversation["history"],
            ):
                if chunk.get("type") == "content":
                    content = chunk.get("content", "")
                    full_response += content
                    yield f"data: {json.dumps({'type': 'content', 'content': content})}\n\n"

                elif chunk.get("type") == "sources":
                    sources = chunk.get("sources", [])
                    yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

                elif chunk.get("type") == "done":
                    # Update conversation history
                    conversation["history"] = chunk.get("conversation_history", [])
                    yield f"data: {json.dumps({'type': 'done', 'response': full_response, 'sources': sources})}\n\n"
                    break

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
        finally:
            if agent:
                await agent.__aexit__(None, None, None)

    return StreamingResponse(
        generate_stream(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream",
        }
    )


@router.delete("/conversations/{conversation_id}")  # type: ignore[misc]
async def delete_conversation(conversation_id: str) -> dict[str, str]:
    """Delete a conversation."""
    if conversation_id not in conversations:
        raise HTTPException(status_code=404, detail="Conversation not found")

    del conversations[conversation_id]
    return {"message": "Conversation deleted"}

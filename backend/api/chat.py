"""
Chat API — EmotionEcho
Endpoint: POST /chat/message
  - Fetches emotion context from session
  - Calls Gemini via agent_service
  - Returns AI response
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.services.agent_service import AgentQuotaError, agent_service
from backend.services.session_service import session_service

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    session_id: str
    user_message: str
    buddy_name: str = "Echo"
    user_name: str = "friend"


@router.post("/message")
async def chat_message(request: ChatRequest):
    """
    On-demand chat endpoint.
    Only called when the user actively sends a message.
    LLM is invoked here — not in /emotion/realtime.
    """
    session = session_service.get(request.session_id)

    # Gracefully handle missing sessions (e.g. first message before any emotion read)
    if session is None:
        session = session_service.get_or_create(request.session_id)

    # Pull emotional context
    current_emotion = session.smoothed_emotion or session.last_emotion or "neutral"
    previous_emotion = session.get_previous_emotion()
    trend = session.get_emotion_trend()
    conversation_history = list(session.conversation_history)

    try:
        reply = agent_service.chat(
            user_message=request.user_message,
            current_emotion=current_emotion,
            previous_emotion=previous_emotion,
            trend=trend,
            conversation_history=conversation_history,
            buddy_name=request.buddy_name or "Echo",
            user_name=request.user_name or "friend",
        )
    except AgentQuotaError as e:
        headers = {}
        if e.retry_after is not None:
            headers["Retry-After"] = str(e.retry_after)
        raise HTTPException(
            status_code=429,
            detail=e.user_message,
            headers=headers,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")

    # Persist both sides of the conversation
    session.add_message("user", request.user_message)
    session.add_message("assistant", reply)

    feeling_better = session_service.is_feeling_better(request.session_id)
    return JSONResponse(content={
        "reply": reply,
        "emotion_context": {
            "current": current_emotion,
            "previous": previous_emotion,
            "trend": trend,
        },
        "feeling_better": feeling_better,
    })


# Keep existing multimodal endpoint if it exists — add it back below if needed
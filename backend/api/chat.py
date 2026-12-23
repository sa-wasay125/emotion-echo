"""
Chat API — EmotionEcho
Endpoints:
  POST /chat/message  — on-demand chat turn (Gemini), with the one-shot
                        "feeling better" milestone folded into Sam's reply
  POST /chat/wrapup   — end-of-session summary + Sam's closing note (Day 10)
"""

import json
import time

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from loguru import logger
from pydantic import BaseModel, Field
from typing import Optional

from backend.services.agent_service import (
    AgentQuotaError,
    agent_service,
    words_say_better,
    words_signal_low,
)
from backend.services.session_service import session_service

router = APIRouter(prefix="/chat", tags=["chat"])


MAX_MESSAGE_CHARS = 2000
MAX_VOICE_BYTES = 2 * 1024 * 1024   # ~60 s of 16 kHz mono WAV


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=100)
    user_message: str = Field(..., max_length=MAX_MESSAGE_CHARS)
    buddy_name: str = Field("Sam", max_length=40)
    buddy_vibe: str = Field("", max_length=80)   # personality picked in onboarding, e.g. "calm & gentle"
    user_name: str = Field("friend", max_length=40)
    opening_line: str = Field("", max_length=500)        # the buddy's on-screen greeting; sent with the first message
    state: Optional[dict] = None                         # client-held session (serverless hosting)


class WrapUpRequest(BaseModel):
    session_id: str
    buddy_vibe: str = ""
    duration_s: Optional[int] = None   # measured by the client from Start → End
    buddy_name: str = "Sam"
    user_name: str = "friend"
    state: Optional[dict] = None


@router.post("/message")
async def chat_message(request: ChatRequest):
    request.user_message = request.user_message.strip()
    if not request.user_message:
        raise HTTPException(status_code=400, detail="Message is empty.")
    if not agent_service.is_ready():
        raise HTTPException(status_code=503, detail="Chat isn't set up on the server (no Gemini API key).")
    """
    On-demand chat endpoint.
    Only called when the user actively sends a message.
    LLM is invoked here — not in /emotion/realtime.
    """
    # Gracefully handle missing sessions (e.g. first message before any emotion read)
    session = session_service.restore(request.session_id, request.state)

    # The greeting the user is replying to was shown client-side; put it in the
    # history so the reply follows on from it instead of greeting them again.
    opening = (request.opening_line or "").strip()[:300]
    if opening and not session.conversation_history:
        session.add_message("assistant", opening)

    # Pull emotional context
    current_emotion = session.smoothed_emotion or session.last_emotion or "neutral"
    previous_emotion = session.get_previous_emotion()
    trend = session.get_emotion_trend()
    conversation_history = list(session.conversation_history)

    # Day 10 — the user's words count as a low point too (sensors are imperfect),
    # and saying they feel better counts as recovery. Decided *before* the LLM call
    # so Sam acknowledges the milestone in this very reply. Committed only on success.
    says_better = words_say_better(request.user_message)
    was_low = session.had_low
    if not says_better and words_signal_low(request.user_message):
        session.mark_low("words")
    feeling_better = session.check_feeling_better(words_say_better=says_better)
    # Listen like a therapist while they're low: from what they say (until they feel better),
    # or a sad face.
    support = not says_better and not feeling_better and (
        words_signal_low(request.user_message)
        or (session.low_source == "words" and not session.feeling_better_fired)
        or current_emotion == "sad"
    )

    try:
        # Gemini calls block for seconds; run them on a worker thread so mood scans keep flowing.
        reply = await run_in_threadpool(
            agent_service.chat,
            user_message=request.user_message,
            current_emotion=current_emotion,
            previous_emotion=previous_emotion,
            trend=trend,
            conversation_history=conversation_history,
            buddy_name=request.buddy_name or "Sam",
            user_name=request.user_name or "friend",
            buddy_vibe=request.buddy_vibe,
            feeling_better=feeling_better,
            support=support,
        )
    except AgentQuotaError as e:
        _undo_milestone(session, feeling_better, was_low)
        headers = {}
        if e.retry_after is not None:
            headers["Retry-After"] = str(e.retry_after)
        raise HTTPException(
            status_code=429,
            detail=e.user_message,
            headers=headers,
        )
    except Exception as e:
        _undo_milestone(session, feeling_better, was_low)
        logger.error(f"Agent error: {type(e).__name__}: {e}")
        raise HTTPException(status_code=502, detail="Couldn't get a reply just now. Try again in a moment.")

    # Persist both sides of the conversation
    session.add_message("user", request.user_message)
    session.add_message("assistant", reply)

    return JSONResponse(content={
        "reply": reply,
        # No mood reads yet (camera off / chat-only): don't present defaults as measurements.
        "emotion_context": {
            "current": current_emotion if session.emotion_history else None,
            "previous": previous_emotion,
            "trend": trend if session.emotion_history else None,
        },
        "feeling_better": feeling_better,
        "state": session.to_state(),
    })


def _undo_milestone(session, fired: bool, was_low: bool):
    """A failed reply never reached the user, so let the milestone fire next time."""
    if fired:
        session.feeling_better_fired = False
        session.feeling_better_at = None
    if not was_low and session.low_source == "words":
        session.had_low = False
        session.low_source = None


@router.post("/voice")
async def chat_voice(
    session_id: str = Form(..., min_length=1, max_length=100),
    audio: UploadFile = File(...),
    buddy_name: str = Form("Sam", max_length=40),
    buddy_vibe: str = Form("", max_length=80),
    user_name: str = Form("friend", max_length=40),
    opening_line: str = Form("", max_length=500),
    state: str = Form(""),
):
    """Call mode: one spoken turn. Gemini transcribes it, then it goes through /message."""
    if not agent_service.is_ready():
        raise HTTPException(status_code=503, detail="Chat isn't set up on the server (no Gemini API key).")
    data = await audio.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty recording.")
    if len(data) > MAX_VOICE_BYTES:
        raise HTTPException(status_code=413, detail="That recording is too long. Keep a turn under about a minute.")
    t0 = time.perf_counter()
    try:
        text = await run_in_threadpool(agent_service.transcribe, data, "audio/wav")
    except AgentQuotaError as e:
        raise HTTPException(status_code=429, detail=e.user_message,
                            headers={"Retry-After": str(e.retry_after)} if e.retry_after else None)
    except Exception as e:
        logger.error(f"Transcription error: {type(e).__name__}: {e}")
        raise HTTPException(status_code=502, detail="Couldn't make out the recording just now. Try again.")
    t_heard = time.perf_counter() - t0
    text = text[:MAX_MESSAGE_CHARS].strip()
    if not text:
        return JSONResponse(content={"transcript": "", "reply": None})
    try:
        parsed = json.loads(state) if state else None
    except ValueError:
        parsed = None
    resp = await chat_message(ChatRequest(
        session_id=session_id, user_message=text, buddy_name=buddy_name,
        buddy_vibe=buddy_vibe, user_name=user_name, opening_line=opening_line,
        state=parsed if isinstance(parsed, dict) else None,
    ))
    body = json.loads(resp.body)
    body["transcript"] = text
    logger.info("Voice turn: transcribe {:.1f}s, reply {:.1f}s", t_heard, time.perf_counter() - t0 - t_heard)
    return JSONResponse(content=body)


@router.post("/wrapup")
async def chat_wrapup(request: WrapUpRequest):
    """
    End-of-session wrap-up: mood journey + stats, and a short closing note from Sam.
    The note falls back to a template if Gemini is unavailable, so the card always renders.
    """
    session = (session_service.restore(request.session_id, request.state)
               if request.state is not None else session_service.get(request.session_id))
    if session is None:
        return JSONResponse(content={"summary": None, "closing_note": None, "note_source": "none"})

    duration = request.duration_s if request.duration_s and request.duration_s > 0 else None
    summary = session.summary(duration_s=duration)
    buddy = (request.buddy_name or "Sam").strip() or "Sam"
    user = (request.user_name or "friend").strip() or "friend"

    note, source = None, "fallback"
    if agent_service.is_ready() and (summary["messages"] > 0 or summary["scans"] > 0):
        try:
            note = await run_in_threadpool(
                agent_service.wrap_up,
                summary,
                list(session.conversation_history),
                buddy_name=buddy,
                user_name=user,
                buddy_vibe=request.buddy_vibe,
            )
            source = "agent" if note else "fallback"
        except Exception as e:  # quota, network — the card still needs a goodbye
            logger.warning("Wrap-up note fell back to template: {}", e)
    if not note:
        note = _fallback_note(summary, user)

    return JSONResponse(content={"summary": summary, "closing_note": note, "note_source": source})


def _fallback_note(summary: dict, user: str) -> str:
    if summary.get("feeling_better") or summary.get("journey") == "improved":
        return f"Really glad you're feeling a bit lighter, {user}. Hold on to whatever helped today — I'm here whenever you need me."
    if summary.get("journey") == "dipped":
        return f"Thanks for staying with it today, {user}. Go easy on yourself tonight, and come back any time — I'll be here."
    if summary.get("messages", 0) == 0:
        return f"Good seeing you, {user}. Whenever you feel like talking, I'm right here."
    return f"Thanks for hanging out, {user}. Take care of yourself — I'm always around when you want to talk."

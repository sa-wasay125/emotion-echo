"""
Mood readings — EmotionEcho
  POST /emotion/reading — a reading the browser already computed (the face and voice
                          models run on the user's device). Updates the session's smoothed
                          mood, low point and "feeling better" milestone, and returns them.

No ML imports here: this route runs on serverless hosting with no models installed.
/emotion/realtime (models on the server) shares apply_reading() so both behave the same.
"""

from typing import Optional

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.services.session_service import EMOTION_VALENCE, session_service

router = APIRouter(prefix="/emotion", tags=["emotion"])

LABELS = tuple(EMOTION_VALENCE)


class ReadingRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=100)
    state: Optional[dict] = None
    no_face: bool = False
    emotion: Optional[str] = Field(None, max_length=20)
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    face_emotion: Optional[str] = Field(None, max_length=20)
    audio_emotion: Optional[str] = Field(None, max_length=20)
    mode: Optional[str] = Field(None, max_length=20)
    latency_ms: float = 0.0


def apply_reading(session_id: str, state: Optional[dict], result: dict, elapsed_ms: float) -> dict:
    """Fold one model result into the session; returns the response body (with new state)."""
    sess = session_service.restore(session_id, state)

    # Nobody in view (and no usable voice) — not a reading. Don't let a guess
    # about an empty frame into the session's mood history.
    if result.get("no_face") or result.get("emotion") not in LABELS:
        return {
            "emotion": None, "confidence": 0.0, "no_face": True,
            "counted": False, "latency_ms": elapsed_ms, "feeling_better": False,
            "state": sess.to_state(),
        }

    emotion = result["emotion"]
    confidence = float(result.get("confidence") or 0.0)
    counted = sess.update_emotion(emotion, confidence)

    # Return the session-smoothed label + its confidence so UI and agent context
    # match. Before any reading has counted, show the raw one.
    has_history = bool(sess.emotion_history)
    out = {
        "emotion": sess.smoothed_emotion if has_history else emotion,
        "confidence": round(sess.smoothed_confidence if has_history else confidence, 4),
        "raw_emotion": emotion,
        "raw_confidence": round(confidence, 4),
        "counted": counted,
        "latency_ms": elapsed_ms,
    }
    for k in ("mode", "face_emotion", "audio_emotion"):
        if result.get(k) is not None:
            out[k] = result[k]
    # Day 10 — one-shot: sensors show recovery after a low point.
    out["feeling_better"] = bool(sess.check_feeling_better())
    out["state"] = sess.to_state()
    return out


@router.post("/reading")
async def emotion_reading(req: ReadingRequest):
    result = {
        "no_face": req.no_face,
        "emotion": req.emotion,
        "confidence": req.confidence,
        "mode": req.mode,
        "face_emotion": req.face_emotion if req.face_emotion in LABELS else None,
        "audio_emotion": req.audio_emotion if req.audio_emotion in LABELS else None,
    }
    return JSONResponse(content=apply_reading(req.session_id, req.state, result, round(req.latency_ms, 1)))

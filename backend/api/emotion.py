"""
Emotion API — EmotionEcho
Endpoints:
  POST /emotion/detect        — original single-shot detection (unchanged)
  POST /emotion/realtime      — lightweight continuous tracking (NO LLM)
"""

import time
import tempfile
import os
from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse

from backend.services.ml_service import ml_service
from backend.services.session_service import session_service


router = APIRouter(prefix="/emotion", tags=["emotion"])


@router.post("/debug-frame")
async def debug_frame(face_image: UploadFile = File(...)):
    """Saves the received frame for inspection."""
    import uuid
    path = f"temp_uploads/debug_{uuid.uuid4().hex[:6]}.jpg"
    with open(path, "wb") as f:
        f.write(await face_image.read())
    return {"saved": path, "size": os.path.getsize(path)}

# ── Existing endpoint (keep unchanged) ───────────────────────────────────────

@router.post("/detect")
async def detect_emotion(
    face_image: UploadFile = File(None),
    audio_file: UploadFile = File(None),
):
    """Original single-shot emotion detection — preserved as-is."""
    face_path = audio_path = None
    try:
        if face_image:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f:
                f.write(await face_image.read())
                face_path = f.name

        if audio_file:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                f.write(await audio_file.read())
                audio_path = f.name

        result = ml_service.predict(face_path=face_path, audio_path=audio_path)
        return JSONResponse(content=result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for path in [face_path, audio_path]:
            if path and os.path.exists(path):
                os.unlink(path)


# ── New realtime endpoint ─────────────────────────────────────────────────────

@router.post("/realtime")
async def realtime_emotion(
    session_id: str = Form(...),
    face_image: UploadFile = File(...),
    audio_file: UploadFile = File(None),
):
    """
    Lightweight continuous emotion tracking.
    - Called every 10–15 seconds by the frontend.
    - Runs ML models ONLY — no LLM, no heavy processing.
    - Updates session emotion history.
    - Target latency: <300ms
    """
    face_path = audio_path = None
    start = time.time()

    try:
        # Save face image to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f:
            f.write(await face_image.read())
            face_path = f.name

        # Save audio if provided (non-empty body; filename optional for some clients)
        if audio_file:
            audio_bytes = await audio_file.read()
            if audio_bytes:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                    f.write(audio_bytes)
                    audio_path = f.name

        # Run ML inference (face required, audio optional)
        result = ml_service.predict(face_path=face_path, audio_path=audio_path)

        emotion = result.get("emotion", "neutral")
        confidence = result.get("confidence", 0.0)

        # Update session — this is the only side-effect of this endpoint
        session_service.update_emotion(session_id, emotion, confidence)

        # Return session-smoothed label so UI + agent context match (reduces single-frame noise)
        sess = session_service.get(session_id)
        display_emotion = (
            (sess.smoothed_emotion or sess.last_emotion) if sess else emotion
        )

        elapsed_ms = round((time.time() - start) * 1000, 1)

        out = {
            "emotion": display_emotion,
            "confidence": round(confidence, 4),
            "latency_ms": elapsed_ms,
        }
        if result.get("mode"):
            out["mode"] = result["mode"]
        if result.get("face_emotion") is not None:
            out["face_emotion"] = result["face_emotion"]
        if result.get("audio_emotion") is not None:
            out["audio_emotion"] = result["audio_emotion"]

        # Day 10 — one-shot: sensors show recovery after a low point.
        # Only reached from scans when the user hasn't said it in chat first.
        out["feeling_better"] = bool(sess and sess.check_feeling_better())

        return JSONResponse(content=out)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Realtime emotion error: {str(e)}")
    finally:
        for path in [face_path, audio_path]:
            if path and os.path.exists(path):
                os.unlink(path)
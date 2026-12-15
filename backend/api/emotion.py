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
from starlette.concurrency import run_in_threadpool
from loguru import logger

from backend.services.ml_service import ml_service
from backend.services.session_service import session_service


router = APIRouter(prefix="/emotion", tags=["emotion"])

MAX_FRAME_BYTES = 5 * 1024 * 1024    # a webcam JPEG is ~30-150 KB
MAX_AUDIO_BYTES = 10 * 1024 * 1024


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
    - Kept light so it can run every few seconds.
    """
    face_path = audio_path = None
    start = time.time()

    if not ml_service.is_ready():
        raise HTTPException(status_code=503, detail="Mood models are still loading.")
    face_bytes = await face_image.read()
    if not face_bytes:
        raise HTTPException(status_code=400, detail="Empty camera frame.")
    if len(face_bytes) > MAX_FRAME_BYTES:
        raise HTTPException(status_code=413, detail="Camera frame is too large.")

    try:
        # Save face image to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f:
            f.write(face_bytes)
            face_path = f.name

        # Save audio if provided (non-empty body; filename optional for some clients)
        if audio_file:
            audio_bytes = await audio_file.read()
            if audio_bytes and len(audio_bytes) <= MAX_AUDIO_BYTES:   # oversized clip: face only
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                    f.write(audio_bytes)
                    audio_path = f.name

        # Run ML inference (face required, audio optional)
        # Off the event loop, so a scan never stalls chat or other requests.
        result = await run_in_threadpool(ml_service.predict, face_path=face_path, audio_path=audio_path)

        elapsed_ms = round((time.time() - start) * 1000, 1)

        # Nobody in view (and no usable voice) — not a reading. Don't let a guess
        # about an empty frame into the session's mood history.
        if not result.get("success", False):
            if result.get("no_face"):
                session_service.get_or_create(session_id)
                return JSONResponse(content={
                    "emotion": None, "confidence": 0.0, "no_face": True,
                    "counted": False, "latency_ms": elapsed_ms, "feeling_better": False,
                })
            raise HTTPException(status_code=500, detail=result.get("error") or "Prediction failed")

        emotion = result.get("emotion", "neutral")
        confidence = result.get("confidence", 0.0)

        # Update session — this is the only side-effect of this endpoint
        counted = session_service.update_emotion(session_id, emotion, confidence)

        # Return the session-smoothed label + its confidence so UI and agent context
        # match. Before any reading has counted, show the raw one.
        sess = session_service.get(session_id)
        has_history = bool(sess and sess.emotion_history)
        display_emotion = sess.smoothed_emotion if has_history else emotion
        display_conf = sess.smoothed_confidence if has_history else confidence

        out = {
            "emotion": display_emotion,
            "confidence": round(display_conf, 4),
            "raw_emotion": emotion,
            "raw_confidence": round(confidence, 4),
            "counted": counted,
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

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Realtime emotion error: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Couldn't read the mood from that frame.")
    finally:
        for path in [face_path, audio_path]:
            if path and os.path.exists(path):
                os.unlink(path)
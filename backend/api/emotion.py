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
from backend.api.reading import apply_reading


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
    state: str = Form(""),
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

        if not result.get("success", False) and not result.get("no_face"):
            raise HTTPException(status_code=500, detail=result.get("error") or "Prediction failed")
        if not result.get("success", False):
            result = {"no_face": True}
        return JSONResponse(content=apply_reading(session_id, _parse_state(state), result, elapsed_ms))

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Realtime emotion error: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Couldn't read the mood from that frame.")
    finally:
        for path in [face_path, audio_path]:
            if path and os.path.exists(path):
                os.unlink(path)

def _parse_state(raw: str):
    """Client-held session state, sent as JSON in a form field. Empty = use the server's memory."""
    if not raw:
        return None
    try:
        import json
        d = json.loads(raw)
        return d if isinstance(d, dict) else None
    except ValueError:
        return None

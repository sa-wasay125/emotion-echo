"""
Speech route: the buddies' real voices, from Murf's streaming model (Falcon).

The Murf key stays on the server. The browser names a buddy, never a voice ID, and the
text is capped, so this can't be used as a general text-to-speech service. Any failure is
a 503 and the browser falls back to the device's own voice.
"""

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from loguru import logger
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.config import settings

router = APIRouter(prefix="/chat", tags=["chat"])

# One voice per buddy: the best-scoring of 17-18 Murf voices auditioned on that buddy's own
# opening line for fit and naturalness. rate is Murf's -50..50 speed offset.
BUDDY_VOICES = {
    "sam": {"voiceId": "en-US-caleb", "rate": -3},    # warm & steady
    "leo": {"voiceId": "en-US-miles", "rate": 2},     # bold & honest
    "mia": {"voiceId": "en-US-audrey", "rate": -6},   # calm & gentle
}
MAX_CHARS = 1200

# Kept open between requests: skips the connection set-up on every line.
_http = httpx.Client(timeout=httpx.Timeout(10.0, connect=4.0))


class SpeakRequest(BaseModel):
    buddy_id: str = Field(..., max_length=20)
    text: str = Field(..., min_length=1, max_length=MAX_CHARS)


def synthesize(buddy_id: str, text: str) -> bytes:
    """MP3 of `text` in the buddy's voice. Raises RuntimeError if Murf can't provide it."""
    body = {
        "text": text,
        **BUDDY_VOICES[buddy_id],
        "model": settings.MURF_MODEL,
        "locale": "en-US",
        "format": "MP3",
        "sampleRate": 24000,
        "channelType": "MONO",
    }
    for attempt in (1, 2):
        try:
            r = _http.post(settings.MURF_URL, json=body, headers={"api-key": settings.MURF_API_KEY.strip()})
            break
        except httpx.TimeoutException as e:
            raise RuntimeError(type(e).__name__) from e
        except httpx.HTTPError as e:
            # A kept-open connection can be dead after the serverless function slept: once more.
            if attempt == 2:
                raise RuntimeError(type(e).__name__) from e
    if r.status_code != 200 or not r.content:
        raise RuntimeError(f"status {r.status_code}")
    return r.content


@router.post("/speak")
async def speak(req: SpeakRequest, request: Request):
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(status_code=403, detail="Not available from other sites")
    if req.buddy_id not in BUDDY_VOICES:
        raise HTTPException(status_code=422, detail="Unknown buddy")
    if not settings.MURF_API_KEY.strip():
        raise HTTPException(status_code=503, detail="Buddy voices aren't set up")
    try:
        audio = await run_in_threadpool(synthesize, req.buddy_id, req.text)
    except RuntimeError as e:
        logger.warning(f"Murf speech failed: {e}")
        raise HTTPException(status_code=503, detail="Buddy voice unavailable")
    return Response(audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})

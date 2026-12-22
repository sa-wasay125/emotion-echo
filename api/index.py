"""
EmotionEcho API on Vercel (serverless Python).

Mood is read in the browser (frontend/js/mood-model.js), so the live API is only the
light part of the backend: session tracking (/emotion/reading) and the Gemini chat
(/chat/message, /chat/voice, /chat/wrapup), and the buddies' Murf voices (/chat/speak). No ML code is loaded here.

Every request carries the session's state and the response returns it updated
(see Session.to_state), so nothing has to survive between function calls.
The site and the API share one address, with the API under /api.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI                                  # noqa: E402
from fastapi.responses import JSONResponse                   # noqa: E402
from loguru import logger                                    # noqa: E402

from backend.api import chat, reading, speech                        # noqa: E402
from backend.config import settings                          # noqa: E402
from backend.models.schemas import HealthResponse            # noqa: E402
from backend.services.agent_service import agent_service    # noqa: E402

logger.remove()
logger.add(sys.stderr, level="INFO", format="{level: <8} | {name}:{function} - {message}")

api = FastAPI(title=settings.APP_NAME, version=settings.APP_VERSION, docs_url=None, redoc_url=None)
api.include_router(reading.router)
api.include_router(chat.router)
api.include_router(speech.router)


@api.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="healthy",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        ml_models_loaded=True,   # the mood models run in the browser
        agent_available=agent_service.is_ready(),
    )


@api.exception_handler(Exception)
async def on_error(request, exc):
    logger.error(f"Unhandled exception on {request.url.path}: {type(exc).__name__}: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# Vercel hands the function the full path (/api/chat/message), so serve the API under /api.
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/api", api)

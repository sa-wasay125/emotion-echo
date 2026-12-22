"""
Backend Configuration
Handles environment variables and application settings.
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Keys
    GOOGLE_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    MURF_API_KEY: str = ""   # buddy voices; without it the browser's own voice is used
    MURF_MODEL: str = "falcon-2.1"
    MURF_URL: str = "https://global.api.murf.ai/v1/speech/stream"

    # ML Models — relative to repository root (parent of backend/)
    ML_PATH: str = "ml"
    FACE_MODEL: str = "models/face_model/best_model.pth"
    AUDIO_MODEL: str = "models/audio_model/best_model.pth"
    FUSION_MODEL: str = "models/fusion_model/best_model.pth"

    # Agent Settings (Gemini) — override in .env; 2.0-flash free tier is often exhausted (429)
    AGENT_MODEL: str = "gemini-2.5-flash"
    AGENT_MAX_TOKENS: int = 1024
    AGENT_TEMPERATURE: float = 0.82
    AGENT_THINKING_BUDGET: int = 128   # Gemini 2.5 thinking tokens per reply; 0 = off (fastest)

    # Session Settings
    SESSION_TIMEOUT: int = 3600

    # Application Settings
    APP_NAME: str = "EmotionEcho"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # CORS
    CORS_ORIGINS: list = ["http://localhost:5500", "http://127.0.0.1:5500", "http://localhost:8000", "http://localhost:3000", "http://localhost:5173"]
    # Extra allowed origins as a regex, e.g. the live site and its Vercel previews:
    # ^https://emotion-echo(-[a-z0-9-]+)?\.vercel\.app$   (set on the deployed server)
    CORS_ORIGIN_REGEX: str = ""

    class Config:
        env_file = "backend/.env"       # run from project root: python -m backend.main
        env_file_encoding = "utf-8"
        case_sensitive = True


# Global settings instance
settings = Settings()

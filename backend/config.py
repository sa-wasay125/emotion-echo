"""
Backend Configuration
Handles environment variables and application settings.
"""

from pydantic_settings import BaseSettings
from pathlib import Path
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Keys
    ANTHROPIC_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    GOOGLE_API_KEY: str = ""
    GEMINI_API_KEY: str = ""

    # ML Models — relative to repository root (parent of backend/)
    ML_PATH: str = "ml"
    FACE_MODEL: str = "models/face_model/best_model.pth"
    AUDIO_MODEL: str = "models/audio_model/best_model.pth"
    FUSION_MODEL: str = "models/fusion_model/best_model.pth"

    # File Upload Settings
    UPLOAD_DIR: str = "temp_uploads"
    MAX_FILE_SIZE: int = 10_000_000  # 10MB
    ALLOWED_IMAGE_TYPES: set = {"image/jpeg", "image/png", "image/jpg"}
    ALLOWED_AUDIO_TYPES: set = {"audio/wav", "audio/mpeg", "audio/mp3"}

    # Agent Settings (Gemini) — override in .env; 2.0-flash free tier is often exhausted (429)
    AGENT_MODEL: str = "gemini-2.5-flash"
    AGENT_MAX_TOKENS: int = 1024
    AGENT_TEMPERATURE: float = 0.82

    # Session Settings
    SESSION_TIMEOUT: int = 3600
    MAX_CONVERSATION_LENGTH: int = 50

    # Application Settings
    APP_NAME: str = "EmotionEcho"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # CORS
    CORS_ORIGINS: list = ["http://localhost:5500", "http://127.0.0.1:5500", "http://localhost:8000", "http://localhost:3000", "http://localhost:5173"]

    class Config:
        env_file = "backend/.env"       # run from project root: python -m backend.main
        env_file_encoding = "utf-8"
        case_sensitive = True


# Global settings instance
settings = Settings()

# Create upload directory if it doesn't exist
Path(settings.UPLOAD_DIR).mkdir(exist_ok=True)
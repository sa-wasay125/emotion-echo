"""
API response models.
Request bodies live next to their routes (backend/api/chat.py) so each endpoint's contract is in one place.
"""

from datetime import datetime

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    app_name: str
    version: str
    ml_models_loaded: bool
    agent_available: bool
    timestamp: datetime = Field(default_factory=datetime.now)
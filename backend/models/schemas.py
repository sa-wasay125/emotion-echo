"""
Pydantic Models for Request/Response Validation
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict, List
from datetime import datetime


# ============================================
# Emotion Detection Models
# ============================================

class EmotionResponse(BaseModel):
    """Response from emotion detection endpoint."""
    success: bool
    emotion: str
    confidence: float
    mode: str  # 'fusion', 'face_only', or 'audio_only'
    face_emotion: Optional[str] = None
    face_confidence: Optional[float] = None
    audio_emotion: Optional[str] = None
    audio_confidence: Optional[float] = None
    probabilities: Dict[str, float]
    timestamp: datetime = Field(default_factory=datetime.now)


class EmotionError(BaseModel):
    """Error response from emotion detection."""
    success: bool = False
    error: str
    timestamp: datetime = Field(default_factory=datetime.now)


# ============================================
# Chat / Agent Models
# ============================================

class ChatMessage(BaseModel):
    """Single chat message."""
    role: str  # 'user' or 'assistant'
    content: str
    emotion: Optional[str] = None  # Current detected emotion
    confidence: Optional[float] = None
    timestamp: datetime = Field(default_factory=datetime.now)


class ChatRequest(BaseModel):
    """Request to chat endpoint."""
    session_id: str
    message: str
    buddy_name: str = "Echo"
    user_name: str = "friend"
    emotion: Optional[str] = None  # Current emotion context
    confidence: Optional[float] = None


class ChatResponse(BaseModel):
    """Response from chat endpoint."""
    session_id: str
    message: str  # Agent's response
    emotion_detected: Optional[str] = None
    should_continue: bool  # Whether to continue conversation
    sentiment_improved: bool  # Whether user seems better
    timestamp: datetime = Field(default_factory=datetime.now)


# ============================================
# Session Models
# ============================================

class SessionCreate(BaseModel):
    """Create new session."""
    user_id: Optional[str] = None


class SessionInfo(BaseModel):
    """Session information."""
    session_id: str
    created_at: datetime
    last_active: datetime
    message_count: int
    initial_emotion: Optional[str] = None
    current_emotion: Optional[str] = None
    emotion_history: List[str] = []
    is_active: bool = True


# ============================================
# Combined Request (Emotion + Chat)
# ============================================

class MultimodalRequest(BaseModel):
    """Combined emotion detection + chat in one request."""
    session_id: str
    user_message: Optional[str] = None  # Optional text message
    # Files come as UploadFile, not in Pydantic model


class MultimodalResponse(BaseModel):
    """Combined emotion + agent response."""
    session_id: str
    
    # Emotion Detection Results
    emotion: str
    confidence: float
    emotion_mode: str
    
    # Agent Response
    agent_message: str
    should_continue: bool
    sentiment_improved: bool
    
    # Session Info
    message_count: int
    emotion_trend: str  # 'improving', 'declining', 'stable'
    
    timestamp: datetime = Field(default_factory=datetime.now)


# ============================================
# Health Check
# ============================================

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    app_name: str
    version: str
    ml_models_loaded: bool
    agent_available: bool
    timestamp: datetime = Field(default_factory=datetime.now)
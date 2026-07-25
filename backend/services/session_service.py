"""
Session Service — EmotionEcho
Manages per-session state: emotion history, conversation history, trend analysis.
"""

import time
from typing import Optional
from collections import deque

# Valence scores for trend calculation (higher = more positive)
EMOTION_VALENCE = {
    "happy":     1.0,
    "surprised": 0.3,
    "neutral":   0.0,
    "fearful":   -0.4,
    "disgust":   -0.5,
    "angry":     -0.7,
    "sad":       -0.8,
}

EMOTION_HISTORY_LIMIT = 10   # max readings stored per session
TREND_WINDOW = 5             # last N readings used for trend
SMOOTH_WINDOW = 5            # confidence-weighted mode over last N scans → stable label for UI + agent
SESSION_TTL_SECONDS = 3600   # sessions expire after 1 hour of inactivity


class Session:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.emotion_history: deque = deque(maxlen=EMOTION_HISTORY_LIMIT)
        self.smoothed_emotion: str = "neutral"
        self.smoothed_confidence: float = 0.0
        self.last_emotion: Optional[str] = None
        self.last_updated: float = time.time()
        self.conversation_history: list = []

    def _smoothed_label(self) -> str:
        """Weighted vote over recent raw readings — reduces face/audio single-frame noise."""
        recent = list(self.emotion_history)[-SMOOTH_WINDOW:]
        if not recent:
            return "neutral"
        scores: dict[str, float] = {}
        for e in recent:
            em = e["emotion"]
            w = float(e.get("confidence") or 1.0)
            scores[em] = scores.get(em, 0.0) + w
        return max(scores, key=scores.get)

    def update_emotion(self, emotion: str, confidence: float = 1.0):
        """Add a new emotion reading and compute smoothed result."""
        # Ignore low confidence readings
        if confidence < 0.55:
            return

        self.emotion_history.append({
            "emotion": emotion,
            "confidence": confidence,
            "timestamp": time.time(),
        })
        self.last_emotion = emotion
        self.last_updated = time.time()

        # Smooth: majority vote over last 3 readings
        recent = list(self.emotion_history)[-3:]
        from collections import Counter
        counts = Counter(e["emotion"] for e in recent)
        self.smoothed_emotion = counts.most_common(1)[0][0]
        avg_conf = sum(e["confidence"] for e in recent) / len(recent)
        self.smoothed_confidence = avg_conf

    def get_previous_emotion(self) -> Optional[str]:
        """Return the second-to-last emotion, if available."""
        history = list(self.emotion_history)
        if len(history) >= 2:
            return history[-2]["emotion"]
        return None

    def get_emotion_trend(self) -> str:
        """
        Compute trend over the last TREND_WINDOW readings using valence scores.
        Returns: 'improving', 'worsening', or 'stable'
        """
        history = list(self.emotion_history)
        if len(history) < 2:
            return "stable"

        window = history[-TREND_WINDOW:]
        scores = [EMOTION_VALENCE.get(e["emotion"], 0.0) for e in window]

        if len(scores) < 2:
            return "stable"

        # Compare first half avg vs second half avg
        mid = len(scores) // 2
        first_half_avg = sum(scores[:mid]) / mid
        second_half_avg = sum(scores[mid:]) / (len(scores) - mid)

        delta = second_half_avg - first_half_avg

        if delta > 0.15:
            return "improving"
        elif delta < -0.15:
            return "worsening"
        else:
            return "stable"

    def add_message(self, role: str, content: str):
        """Append a message to conversation history."""
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": time.time(),
        })

    def is_expired(self) -> bool:
        return (time.time() - self.last_updated) > SESSION_TTL_SECONDS


class SessionService:
    def __init__(self):
        self._sessions: dict[str, Session] = {}

    def _cleanup_expired(self):
        """Remove sessions that have exceeded TTL."""
        expired = [sid for sid, s in self._sessions.items() if s.is_expired()]
        for sid in expired:
            del self._sessions[sid]

    def get_or_create(self, session_id: str) -> Session:
        self._cleanup_expired()
        if session_id not in self._sessions:
            self._sessions[session_id] = Session(session_id)
        return self._sessions[session_id]

    def get(self, session_id: str) -> Optional[Session]:
        return self._sessions.get(session_id)

    def update_emotion(self, session_id: str, emotion: str, confidence: float = 1.0):
        session = self.get_or_create(session_id)
        session.update_emotion(emotion, confidence)

    def get_emotion_trend(self, session_id: str) -> str:
        session = self.get(session_id)
        if not session:
            return "stable"
        return session.get_emotion_trend()

    def is_feeling_better(self, session_id: str) -> bool:
        """
        Returns True if the user has shown 3+ consecutive positive emotions
        (happy or neutral) after a period of negative ones.
        """
        session = self.get(session_id)
        if not session:
            return False
        history = list(session.emotion_history)
        if len(history) < 4:
            return False
        # Check last 3 are positive
        positive = {'happy', 'neutral', 'surprised'}
        last_three = [e['emotion'] for e in history[-3:]]
        if not all(e in positive for e in last_three):
            return False
        # Check there was negativity before
        earlier = [e['emotion'] for e in history[:-3]]
        negative = {'sad', 'angry', 'fearful', 'disgusted', 'disgust'}
        return any(e in negative for e in earlier)

    def delete(self, session_id: str):
        self._sessions.pop(session_id, None)


# Singleton instance
session_service = SessionService()
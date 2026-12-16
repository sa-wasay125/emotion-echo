"""
Session Service — EmotionEcho
Manages per-session state: emotion history, conversation history, trend analysis,
the one-shot "feeling better" milestone (Day 10) and the end-of-session summary.
"""

import time
from collections import Counter, deque
from typing import Optional

from backend.config import settings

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

POSITIVE_EMOTIONS = {"happy", "neutral", "surprised"}
NEGATIVE_EMOTIONS = {"sad", "angry", "fearful", "disgust", "disgusted"}

EMOTION_HISTORY_LIMIT = 10   # max readings in the rolling window (trend / smoothing)
TREND_WINDOW = 5             # last N readings used for trend
SMOOTH_WINDOW = 3            # confidence-weighted vote over last N scans → stable label for UI + agent
MIN_CONFIDENCE = 0.40        # below this a reading is too unsure to count (7 classes: chance ≈ 0.14)
SESSION_TTL_SECONDS = settings.SESSION_TIMEOUT   # inactivity before a session expires (default 1h)
READING_LOG_LIMIT = 720      # full-session log for the wrap-up summary (~2h at 10s scans)
STATE_MESSAGES_LIMIT = 60    # conversation turns carried in the client-held state
RECOVERY_READINGS = 3        # consecutive non-negative readings after a low point = recovered


class Session:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.created_at: float = time.time()
        self.emotion_history: deque = deque(maxlen=EMOTION_HISTORY_LIMIT)
        self.reading_log: deque = deque(maxlen=READING_LOG_LIMIT)
        self.smoothed_emotion: str = "neutral"
        self.smoothed_confidence: float = 0.0
        self.last_emotion: Optional[str] = None
        self.last_updated: float = time.time()
        self.conversation_history: list = []

        # Day 10 — feeling-better milestone.
        # had_low is sticky: once we've seen a genuine low point it survives the
        # rolling-window cap, so recovery is always measured against it.
        self.had_low: bool = False
        self.low_source: Optional[str] = None          # 'sensors' | 'words'
        self.readings_since_low: int = 0
        self.feeling_better_fired: bool = False
        self.feeling_better_at: Optional[float] = None

    # ── Client-held state ─────────────────────────────────────────────
    # Serverless hosting keeps nothing between requests, so the browser holds the session
    # and sends it back with each call. The same logic runs either way.
    def to_state(self) -> dict:
        def reading(e):
            return {"emotion": e["emotion"], "confidence": round(float(e["confidence"]), 4),
                    "timestamp": round(float(e["timestamp"]), 1)}
        return {
            "v": 1,
            "created_at": round(self.created_at, 1),
            "emotion_history": [reading(e) for e in self.emotion_history],
            "reading_log": [reading(e) for e in self.reading_log],
            "smoothed_emotion": self.smoothed_emotion,
            "smoothed_confidence": round(float(self.smoothed_confidence), 4),
            "last_emotion": self.last_emotion,
            "conversation_history": [
                {"role": m["role"], "content": m["content"], "timestamp": round(float(m.get("timestamp", 0)), 1)}
                for m in self.conversation_history[-STATE_MESSAGES_LIMIT:]
            ],
            "had_low": self.had_low,
            "low_source": self.low_source,
            "readings_since_low": self.readings_since_low,
            "feeling_better_fired": self.feeling_better_fired,
            "feeling_better_at": self.feeling_better_at,
        }

    @classmethod
    def from_state(cls, session_id: str, d: dict) -> "Session":
        """Rebuild a session from client-held state. Anything malformed is dropped, never trusted."""
        s = cls(session_id)
        if not isinstance(d, dict):
            return s
        labels = set(EMOTION_VALENCE)

        def readings(items, limit):
            out = []
            for e in (items if isinstance(items, list) else [])[-limit:]:
                try:
                    em, conf = str(e["emotion"]), float(e["confidence"])
                    if em in labels and 0.0 <= conf <= 1.0:
                        out.append({"emotion": em, "confidence": conf, "timestamp": float(e.get("timestamp") or 0)})
                except (KeyError, TypeError, ValueError):
                    continue
            return out

        s.emotion_history.extend(readings(d.get("emotion_history"), EMOTION_HISTORY_LIMIT))
        s.reading_log.extend(readings(d.get("reading_log"), READING_LOG_LIMIT))
        msgs = d.get("conversation_history")
        for m in (msgs if isinstance(msgs, list) else [])[-STATE_MESSAGES_LIMIT:]:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
                s.conversation_history.append({"role": m["role"], "content": m["content"][:4000],
                                               "timestamp": float(m.get("timestamp") or 0)})
        try:
            s.created_at = float(d.get("created_at") or s.created_at)
            s.readings_since_low = max(0, int(d.get("readings_since_low") or 0))
            s.feeling_better_at = float(d["feeling_better_at"]) if d.get("feeling_better_at") else None
        except (TypeError, ValueError):
            pass
        s.had_low = bool(d.get("had_low"))
        s.low_source = d.get("low_source") if d.get("low_source") in ("sensors", "words") else None
        s.feeling_better_fired = bool(d.get("feeling_better_fired"))
        if s.emotion_history:
            s.smoothed_emotion, s.smoothed_confidence = s._smooth()
            s.last_emotion = s.emotion_history[-1]["emotion"]
        return s

    # ── Emotion readings ──────────────────────────────────────────────
    def _smooth(self) -> tuple[str, float]:
        """
        Confidence-weighted vote over the last SMOOTH_WINDOW readings — reduces
        single-frame noise. Ties go to the most recent reading (not the oldest).
        Returns (label, mean confidence of the readings that voted for it).
        """
        recent = list(self.emotion_history)[-SMOOTH_WINDOW:]
        if not recent:
            return "neutral", 0.0
        scores: dict[str, float] = {}
        last_seen: dict[str, int] = {}
        for i, e in enumerate(recent):
            em = e["emotion"]
            scores[em] = scores.get(em, 0.0) + float(e.get("confidence") or 0.0)
            last_seen[em] = i
        label = max(scores, key=lambda k: (round(scores[k], 6), last_seen[k]))
        votes = [e["confidence"] for e in recent if e["emotion"] == label]
        return label, sum(votes) / len(votes)

    def update_emotion(self, emotion: str, confidence: float = 1.0) -> bool:
        """Add a new emotion reading and recompute the smoothed label. Returns False if too unsure to count."""
        if confidence < MIN_CONFIDENCE:
            self.last_updated = time.time()
            return False

        reading = {
            "emotion": emotion,
            "confidence": confidence,
            "timestamp": time.time(),
        }
        self.emotion_history.append(reading)
        self.reading_log.append(reading)
        self.last_emotion = emotion
        self.last_updated = time.time()

        self.smoothed_emotion, self.smoothed_confidence = self._smooth()
        recent = list(self.emotion_history)[-3:]

        # Low-point tracking: 2 of the last 3 readings negative (current one included)
        # = a real dip, not a single misread frame. A positive reading right after
        # the dip counts toward recovery, not as more of the dip.
        neg_recent = sum(1 for e in recent if e["emotion"] in NEGATIVE_EMOTIONS)
        if emotion in NEGATIVE_EMOTIONS and neg_recent >= 2:
            self.mark_low("sensors")
        elif self.had_low:
            if emotion in NEGATIVE_EMOTIONS:
                self.readings_since_low = 0
            else:
                self.readings_since_low += 1
        return True

    def mark_low(self, source: str):
        """Record a low point (from sensors or the user's own words)."""
        if not self.had_low:
            self.low_source = source
        self.had_low = True
        self.readings_since_low = 0

    def sensors_recovered(self) -> bool:
        """Last RECOVERY_READINGS readings all non-negative, and all came after the low."""
        if not self.had_low or self.readings_since_low < RECOVERY_READINGS:
            return False
        last = [e["emotion"] for e in list(self.emotion_history)[-RECOVERY_READINGS:]]
        return len(last) == RECOVERY_READINGS and all(e in POSITIVE_EMOTIONS for e in last)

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

    # ── Conversation ──────────────────────────────────────────────────
    def add_message(self, role: str, content: str):
        """Append a message to conversation history."""
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": time.time(),
        })
        self.last_updated = time.time()

    def is_expired(self) -> bool:
        return (time.time() - self.last_updated) > SESSION_TTL_SECONDS

    # ── Feeling-better milestone ──────────────────────────────────────
    def check_feeling_better(self, words_say_better: bool = False) -> bool:
        """
        One-shot: returns True the first time the user has recovered from a
        low point (sensors back to non-negative, or they say so themselves).
        Every later call returns False so the milestone is acknowledged once.
        """
        if self.feeling_better_fired or not self.had_low:
            return False
        if self.sensors_recovered() or words_say_better:
            self.feeling_better_fired = True
            self.feeling_better_at = time.time()
            return True
        return False

    # ── Wrap-up summary ───────────────────────────────────────────────
    def _mood_of(self, readings: list) -> Optional[str]:
        if not readings:
            return None
        scores: dict[str, float] = {}
        for e in readings:
            scores[e["emotion"]] = scores.get(e["emotion"], 0.0) + float(e.get("confidence") or 1.0)
        return max(scores, key=scores.get)

    def summary(self, duration_s: Optional[int] = None) -> dict:
        log = list(self.reading_log)
        counts = Counter(e["emotion"] for e in log)
        start_mood = self._mood_of(log[:3])
        end_mood = self._mood_of(log[-3:])

        def avg_valence(rs):
            return sum(EMOTION_VALENCE.get(e["emotion"], 0.0) for e in rs) / len(rs) if rs else 0.0

        third = max(1, len(log) // 3)
        shift = round(avg_valence(log[-third:]) - avg_valence(log[:third]), 3) if len(log) >= 2 else 0.0
        if self.feeling_better_fired or shift > 0.15:
            journey = "improved"
        elif shift < -0.15:
            journey = "dipped"
        else:
            journey = "steady"

        user_msgs = sum(1 for m in self.conversation_history if m["role"] == "user")
        return {
            "duration_s": int(duration_s if duration_s is not None else time.time() - self.created_at),
            "scans": len(log),
            "messages": user_msgs,
            "emotion_counts": dict(counts),
            "dominant": counts.most_common(1)[0][0] if counts else None,
            "start_mood": start_mood,
            "end_mood": end_mood,
            "valence_shift": shift,
            "journey": journey,
            "had_low": self.had_low,
            "feeling_better": self.feeling_better_fired,
        }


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

    def restore(self, session_id: str, state: Optional[dict]) -> Session:
        """Use the client-held state when it's sent (serverless), else the in-memory session."""
        if state is None:
            return self.get_or_create(session_id)
        self._cleanup_expired()
        session = Session.from_state(session_id, state)
        self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> Optional[Session]:
        return self._sessions.get(session_id)

    def update_emotion(self, session_id: str, emotion: str, confidence: float = 1.0) -> bool:
        session = self.get_or_create(session_id)
        return session.update_emotion(emotion, confidence)

    def get_emotion_trend(self, session_id: str) -> str:
        session = self.get(session_id)
        if not session:
            return "stable"
        return session.get_emotion_trend()

    def delete(self, session_id: str):
        self._sessions.pop(session_id, None)


# Singleton instance
session_service = SessionService()

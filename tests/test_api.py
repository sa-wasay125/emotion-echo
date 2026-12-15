"""
API tests for the EmotionEcho backend.

Run from the project root:   python -m pytest tests -q

The real ML models are loaded (startup runs), but Gemini is never called:
agent_service is patched, so the tests are free, offline and deterministic.
"""
import asyncio
import io
import uuid

import httpx

import numpy as np
import pytest
from PIL import Image

from backend.main import app
from backend.services import agent_service as agent_mod
from backend.services.agent_service import agent_service, AgentQuotaError
from backend.services.ml_service import ml_service
from backend.services.session_service import session_service


class Client:
    """Sync client over httpx's ASGI transport (works with any httpx version,
    unlike older starlette TestClients). Runs app startup once: models load + warm up."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.loop.run_until_complete(app.router.startup())
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    def get(self, url, **kw):
        return self.loop.run_until_complete(self.http.get(url, **kw))

    def post(self, url, **kw):
        return self.loop.run_until_complete(self.http.post(url, **kw))

    def close(self):
        self.loop.run_until_complete(self.http.aclose())
        self.loop.close()


@pytest.fixture(scope="session")
def client():
    c = Client()
    yield c
    c.close()


@pytest.fixture
def sid():
    return f"test-{uuid.uuid4().hex[:10]}"


@pytest.fixture
def gemini(monkeypatch):
    """Fake Gemini: records calls, replies with a fixed line."""
    calls = []

    def fake_chat(**kw):
        calls.append(kw)
        return "That sounds like a lot. What's weighing on you most?"

    monkeypatch.setattr(agent_service, "is_ready", lambda: True)
    monkeypatch.setattr(agent_service, "chat", fake_chat)
    monkeypatch.setattr(agent_service, "wrap_up", lambda *a, **k: "Take care tonight.")
    return calls


def jpeg(w=640, h=480, color=128) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((h, w, 3), color, np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


def send(client, sid, text, **extra):
    return client.post("/chat/message", json={"session_id": sid, "user_message": text, **extra})


# ── Health ────────────────────────────────────────────────────────────────────

def test_health_reports_models_and_agent(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy"
    assert body["ml_models_loaded"] is True
    assert isinstance(body["agent_available"], bool)


# ── Chat ──────────────────────────────────────────────────────────────────────

def test_chat_reply_and_history(client, sid, gemini):
    r = send(client, sid, "  work has been a lot lately  ", buddy_name="Mia", user_name="Alex")
    assert r.status_code == 200
    body = r.json()
    assert body["reply"].startswith("That sounds like a lot")
    # No mood reads yet: the context must not pretend to have measured anything.
    assert body["emotion_context"]["current"] is None
    assert body["emotion_context"]["trend"] is None
    assert gemini[0]["user_message"] == "work has been a lot lately"   # trimmed
    assert gemini[0]["buddy_name"] == "Mia" and gemini[0]["user_name"] == "Alex"
    hist = session_service.get(sid).conversation_history
    assert [m["role"] for m in hist] == ["user", "assistant"]


def test_opening_line_added_once(client, sid, gemini):
    hello = "Hi Alex. How are you feeling right now?"
    send(client, sid, "okay I guess", opening_line=hello)
    send(client, sid, "still here", opening_line=hello)   # a resend must not duplicate it
    hist = session_service.get(sid).conversation_history
    assert sum(1 for m in hist if m["content"] == hello) == 1
    assert hist[0] == {**hist[0], "role": "assistant", "content": hello}


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_chat_rejects_empty(client, sid, gemini, text):
    r = send(client, sid, text)
    assert r.status_code == 400
    assert r.json()["detail"] == "Message is empty."
    assert not gemini


def test_chat_rejects_too_long(client, sid, gemini):
    assert send(client, sid, "x" * 2000).status_code == 200
    assert send(client, sid, "x" * 2001).status_code == 422


def test_chat_without_key_is_503(client, sid, monkeypatch):
    monkeypatch.setattr(agent_service, "is_ready", lambda: False)
    r = send(client, sid, "hello")
    assert r.status_code == 503
    assert "Gemini" in r.json()["detail"]


def test_chat_quota_is_429_with_retry_after(client, sid, monkeypatch):
    def boom(**kw):
        raise AgentQuotaError("Rate limited.", retry_after=42)
    monkeypatch.setattr(agent_service, "is_ready", lambda: True)
    monkeypatch.setattr(agent_service, "chat", boom)
    r = send(client, sid, "hello")
    assert r.status_code == 429
    assert r.headers.get("retry-after") == "42"


def test_chat_failure_is_502_and_keeps_history_clean(client, sid, monkeypatch):
    def boom(**kw):
        raise RuntimeError("network down")
    monkeypatch.setattr(agent_service, "is_ready", lambda: True)
    monkeypatch.setattr(agent_service, "chat", boom)
    r = send(client, sid, "I feel awful today")
    assert r.status_code == 502
    assert "network down" not in r.json()["detail"]   # internals don't leak to users
    s = session_service.get(sid)
    assert not any(m["role"] == "user" for m in s.conversation_history)
    assert not s.had_low   # the low point from these words is undone, since no one replied


def test_feeling_better_from_words_fires_once(client, sid, gemini):
    send(client, sid, "I feel awful and really sad today")
    first = send(client, sid, "thanks, I actually feel better now").json()
    again = send(client, sid, "yeah I feel better").json()
    assert first["feeling_better"] is True
    assert again["feeling_better"] is False


# ── Gemini reply parsing ──────────────────────────────────────────────────────

class _Part:
    def __init__(self, text): self.text = text

class _Resp:
    def __init__(self, parts):
        self.candidates = [type("C", (), {"content": type("X", (), {"parts": parts})(), "finish_reason": 1})()]


def test_reply_text_joins_all_parts():
    assert agent_mod._reply_text(_Resp([_Part("Hey "), _Part("there.")])) == "Hey there."


def test_reply_text_handles_empty():
    assert agent_mod._reply_text(_Resp([])) == ""
    assert agent_mod._reply_text(type("R", (), {"candidates": []})()) == ""


# ── Mood reads ────────────────────────────────────────────────────────────────

def scan(client, sid, image: bytes):
    return client.post("/emotion/realtime", data={"session_id": sid},
                       files={"face_image": ("f.jpg", image, "image/jpeg")})


def test_scan_without_face_is_not_counted(client, sid):
    r = scan(client, sid, jpeg())
    assert r.status_code == 200
    body = r.json()
    assert body["no_face"] is True and body["counted"] is False and body["emotion"] is None
    assert not session_service.get(sid).emotion_history


def test_scan_with_unreadable_image_is_not_counted(client, sid):
    r = scan(client, sid, b"definitely not a jpeg")
    assert r.status_code == 200
    assert r.json()["no_face"] is True


def test_scan_rejects_empty_and_huge_frames(client, sid):
    assert scan(client, sid, b"").status_code == 400
    assert scan(client, sid, b"\0" * (5 * 1024 * 1024 + 1)).status_code == 413


def test_scan_while_models_load_is_503(client, sid, monkeypatch):
    monkeypatch.setattr(ml_service, "is_ready", lambda: False)
    assert scan(client, sid, jpeg()).status_code == 503


# ── Wrap-up ───────────────────────────────────────────────────────────────────

def test_wrapup_unknown_session(client, gemini):
    body = client.post("/chat/wrapup", json={"session_id": "never-seen"}).json()
    assert body["summary"] is None and body["note_source"] == "none"


def test_wrapup_empty_session(client, sid, gemini):
    scan(client, sid, jpeg())   # session exists (a no-face scan), but nothing was counted or said
    r = client.post("/chat/wrapup", json={"session_id": sid, "user_name": "Alex"})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["messages"] == 0 and body["summary"]["scans"] == 0
    assert body["note_source"] == "fallback"
    assert "Alex" in body["closing_note"]


def test_wrapup_uses_agent_note(client, sid, gemini):
    send(client, sid, "long day")
    r = client.post("/chat/wrapup", json={"session_id": sid, "user_name": "Alex", "duration_s": 95})
    body = r.json()
    assert body["note_source"] == "agent" and body["closing_note"] == "Take care tonight."
    assert body["summary"]["messages"] == 1 and body["summary"]["duration_s"] == 95


def test_wrapup_falls_back_when_gemini_fails(client, sid, gemini, monkeypatch):
    send(client, sid, "long day")
    def boom(*a, **k):
        raise RuntimeError("quota")
    monkeypatch.setattr(agent_service, "wrap_up", boom)
    body = client.post("/chat/wrapup", json={"session_id": sid, "user_name": "Alex"}).json()
    assert body["note_source"] == "fallback" and "Alex" in body["closing_note"]


def test_gemini_timeout_gives_up(monkeypatch):
    """A stalled Gemini call must fail fast (under the frontend's 30 s), not hang."""
    import time
    if not agent_service._key:
        pytest.skip("no Gemini key configured")

    class StalledChat:
        def send_message(self, *_a, **_k):
            time.sleep(3)

    class StalledModel:
        def __init__(self, *_a, **_k): pass
        def start_chat(self, **_k): return StalledChat()

    monkeypatch.setattr(agent_mod.genai, "GenerativeModel", StalledModel)
    monkeypatch.setattr(agent_mod, "GEMINI_TIMEOUT_S", 0.5)
    t = time.time()
    with pytest.raises(TimeoutError):
        agent_service._generate("system", [], "hello")
    assert time.time() - t < 2

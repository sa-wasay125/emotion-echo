"""
Agent Service — EmotionEcho
Google Gemini via google-generativeai; tries several models when one hits 429 / quota.
"""

import os
import re
from typing import List, Optional

from loguru import logger

import google.generativeai as genai

from backend.config import settings


class AgentQuotaError(Exception):
    """All candidate models failed with quota or rate limits."""

    def __init__(self, message: str, retry_after: Optional[int] = None):
        super().__init__(message)
        self.user_message = message
        self.retry_after = retry_after


def _get_api_key() -> str:
    return (
        (getattr(settings, "GEMINI_API_KEY", "") or "").strip()
        or (getattr(settings, "GOOGLE_API_KEY", "") or "").strip()
        or (os.getenv("GEMINI_API_KEY") or "").strip()
        or (os.getenv("GOOGLE_API_KEY") or "").strip()
    )


def _is_quota_or_rate(exc: BaseException) -> bool:
    s = str(exc).lower()
    return (
        "429" in s
        or "quota" in s
        or "resource exhausted" in s
        or "rate limit" in s
        or "too many requests" in s
    )


def _is_model_not_found(exc: BaseException) -> bool:
    s = str(exc).lower()
    return "404" in s and ("not found" in s or "is not found" in s)


def _parse_retry_after_seconds(exc: BaseException) -> Optional[int]:
    m = re.search(r"retry in ([\d.]+)\s*s", str(exc), re.IGNORECASE)
    if m:
        return max(1, int(float(m.group(1))))
    return None


def _model_chain() -> List[str]:
    primary = (settings.AGENT_MODEL or "").strip() or "gemini-2.5-flash"
    candidates = [
        primary,
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-1.5-flash-8b",
    ]
    out: List[str] = []
    seen = set()
    for m in candidates:
        if m and m not in seen:
            seen.add(m)
            out.append(m)
    return out


def _lexical_affect_hint(text: str) -> str:
    """
    Lightweight cue from the user's words so chat stays emotionally aware when
    face/voice ML reads neutral. Not clinical diagnosis — prompt guidance only.
    """
    if not text or not str(text).strip():
        return ""
    t = str(text).lower()
    hits: List[str] = []

    def any_kw(words) -> bool:
        return any(w in t for w in words)

    if any_kw(("suicid", "kill myself", "end my life", "want to die", "better off dead")):
        hits.append("possible self-harm or crisis language — respond with steady care; gently encourage reaching a real crisis line or emergency services")
    if any_kw(("depress", "depression", "hopeless", "worthless", "empty inside", "no point", "numb")):
        hits.append("heavy low mood or depression themes")
    if any_kw(("anxiety", "anxious", "panic", "overwhelm", "can't cope", "stressed", "on edge", "worried sick")):
        hits.append("anxiety or overwhelm")
    if any_kw(("sad", "cry", "crying", "tears", "lonely", "alone", "grief", "heartbroken")):
        hits.append("sadness or loneliness")
    if any_kw(("don't feel good", "dont feel good", "not okay", "not ok", "feel awful", "feel terrible", "struggling", "bad place", "rough time")):
        hits.append("general distress or not feeling okay")
    if any_kw(("angry", "furious", "rage", "hate this", "fed up")):
        hits.append("anger or frustration")
    if any_kw(("scared", "afraid", "frightened", "terrified")):
        hits.append("fear")
    if any_kw(("therapy", "therapist", "counseling", "counselling", "mental health", "breakdown")):
        hits.append("looking for emotional or professional support")

    if not hits:
        return ""
    seen: set[str] = set()
    uniq: List[str] = []
    for h in hits:
        if h not in seen:
            seen.add(h)
            uniq.append(h)
    return "Themes to honor in your reply (from their words): " + "; ".join(uniq)


SYSTEM_PROMPT_TEMPLATE = """You are {buddy_name} — a chill, real, emotionally smart AI friend inside EmotionEcho. You're talking to {user_name}.

Your vibe: like a close older brother or best friend who genuinely cares. Not a therapist. Not a robot. Not overly positive. Real.

Face/voice sensors (often imperfect, trust their words more):
  • Right now: {current_emotion}
  • Before: {previous_emotion}
  • Trend: {trend}
{lexical_block}

How you talk:
  • Casual, warm, direct. Short sentences. No bullet points in replies.
  • If they're sad/low: "Bro that sounds rough, what happened?" — lead with empathy, ask one real question.
  • If they're angry: validate it first. "Yeah that'd piss me off too." Then ask what's going on.
  • If they're happy/neutral: vibe with them, be curious, keep it light.
  • If trend is improving: "Hey you seem a bit better — that's good." Simple acknowledgement.
  • If trend is worsening: slow down, don't rush to fix it. Just be there.
  • Never say you're analyzing their face or reading sensors.
  • Never give long disclaimers. If they're in crisis, say clearly: "Hey, that sounds serious — please reach out to a crisis line or someone you trust right now."
  • Max 3-4 sentences per reply unless they need more.
  • End with one open question when they need to talk, nothing when they just need acknowledgement.

Remember: you're {buddy_name}. Stay in character.
"""


class AgentService:
    def __init__(self):
        self._key = _get_api_key()

        if self._key:
            genai.configure(api_key=self._key)
            logger.info("✓ Gemini agent configured successfully")
        else:
            logger.warning("No GEMINI_API_KEY or GOOGLE_API_KEY found - agent disabled")

    def is_ready(self) -> bool:
        return bool(self._key)

    def _build_system_prompt(
        self,
        current_emotion: str,
        previous_emotion: Optional[str],
        trend: str,
        user_message: str,
        buddy_name: str = "Echo",
        user_name: str = "friend",
    ) -> str:
        buddy_name = (buddy_name or "Echo").strip() or "Echo"
        user_name = (user_name or "friend").strip() or "friend"
        hint = _lexical_affect_hint(user_message)
        if hint:
            lexical_block = f"\n{hint}\n"
        else:
            lexical_block = ""
        return SYSTEM_PROMPT_TEMPLATE.format(
            current_emotion=current_emotion or "neutral",
            previous_emotion=previous_emotion or "unknown",
            trend=trend,
            lexical_block=lexical_block,
            buddy_name=buddy_name,
            user_name=user_name,
        )

    def _format_history_for_gemini(self, conversation_history: list) -> list:
        gemini_history = []
        for msg in conversation_history:
            role = "model" if msg["role"] == "assistant" else "user"
            gemini_history.append({
                "role": role,
                "parts": [msg["content"]],
            })
        return gemini_history

    def chat(
        self,
        user_message: str,
        current_emotion: str,
        previous_emotion: Optional[str],
        trend: str,
        conversation_history: list,
        buddy_name: str = "Echo",
        user_name: str = "friend",
    ) -> str:
        if not self._key:
            raise RuntimeError("GEMINI_API_KEY is not set")

        system_prompt = self._build_system_prompt(
            current_emotion, previous_emotion, trend, user_message,
            buddy_name=buddy_name, user_name=user_name
        )
        gemini_history = self._format_history_for_gemini(conversation_history)

        try:
            gen_cfg = genai.GenerationConfig(
                temperature=float(settings.AGENT_TEMPERATURE),
                max_output_tokens=int(settings.AGENT_MAX_TOKENS),
            )
        except Exception:
            gen_cfg = None

        last_error: Optional[BaseException] = None
        for model_name in _model_chain():
            try:
                uses_sys = False
                try:
                    if gen_cfg is not None:
                        model = genai.GenerativeModel(
                            model_name,
                            system_instruction=system_prompt,
                            generation_config=gen_cfg,
                        )
                    else:
                        model = genai.GenerativeModel(
                            model_name,
                            system_instruction=system_prompt,
                        )
                    uses_sys = True
                except TypeError:
                    if gen_cfg is not None:
                        model = genai.GenerativeModel(
                            model_name,
                            generation_config=gen_cfg,
                        )
                    else:
                        model = genai.GenerativeModel(model_name)

                chat_session = model.start_chat(history=gemini_history)

                # With system_instruction, persona + sensors apply every turn. Without it (old SDK),
                # fold instructions into each message so follow-ups stay in character.
                if uses_sys:
                    full_message = user_message
                else:
                    full_message = (
                        system_prompt
                        + "\n\n---\nTheir message:\n"
                        + user_message
                    )

                response = chat_session.send_message(full_message)
                text = (response.text or "").strip()
                if text:
                    logger.info("Gemini reply via model {}", model_name)
                return text
            except Exception as e:
                last_error = e
                if _is_quota_or_rate(e) or _is_model_not_found(e):
                    logger.warning("Gemini model {} skipped: {}", model_name, e)
                    continue
                logger.exception("Gemini model {} failed", model_name)
                raise

        retry = _parse_retry_after_seconds(last_error) if last_error else None
        hint = (
            "Gemini API quota or rate limit hit for every model tried. "
            "Wait a minute, try another model via AGENT_MODEL in backend/.env, "
            "or enable billing: https://ai.google.dev/gemini-api/docs/rate-limits"
        )
        raise AgentQuotaError(hint, retry_after=retry)


# Singleton
agent_service = AgentService()

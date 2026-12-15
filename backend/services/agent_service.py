"""
Agent Service — EmotionEcho
Google Gemini via google-generativeai; tries several models when one hits 429 / quota.
"""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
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


def _vibe_line(vibe: str) -> str:
    """Personality chosen in onboarding (e.g. 'calm & gentle'); sanitized, short."""
    v = re.sub(r"[^\w\s&,'-]", "", str(vibe or "")).strip()[:40]
    return v or "warm & steady"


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
    if any_kw(("anxiety", "anxious", "panic", "overwhelm", "can't cope", "cant cope", "stressed", "stress", "on edge", "worried",
               "nervous", "freaking out", "scared about", "dreading")):
        hits.append("anxiety or overwhelm")
    if any_kw(("sad", "cry", "crying", "tears", "lonely", "alone", "grief", "heartbroken")):
        hits.append("sadness or loneliness")
    if any_kw(("don't feel good", "dont feel good", "not okay", "not ok", "feel awful", "feel terrible", "struggling", "bad place", "rough time",
               "rough day", "bad day", "awful day", "terrible day", "failing", "failure", "crushing me", "crushed", "burnt out", "burned out",
               "burnout", "exhausted", "drained", "can't do this", "cant do this", "falling apart", "drowning", "miserable", "upset", "hurting",
               "messed up", "screwed up", "everything is wrong", "nothing is going right", "hate my life", "so tired of")):
        hits.append("general distress or not feeling okay")
    if any_kw(("angry", "furious", "rage", "hate this", "fed up", "frustrated", "frustrating", "pissed", "annoyed", "irritated", "so mad")):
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


_DISTRESS_TAGS = (
    "self-harm", "low mood", "anxiety", "sadness", "distress", "anger", "fear",
)


def words_signal_low(text: str) -> bool:
    """True when the user's own words show distress (sticky low point for Day 10)."""
    hint = _lexical_affect_hint(text)
    return bool(hint) and any(tag in hint for tag in _DISTRESS_TAGS)


_BETTER_PHRASES = (
    "feel better", "feeling better", "feel a bit better", "feeling a bit better",
    "feel a lot better", "feeling a lot better", "feel much better", "feeling much better",
    "i'm better", "im better", "i am better", "doing better", "i'm good now", "im good now",
    "i'm okay now", "im okay now", "i'm ok now", "im ok now", "that helped", "this helped",
    "you helped", "feel lighter", "feeling lighter", "calmer now", "feel calmer", "feeling calmer",
)
_NEGATED_BETTER = ("not feeling better", "don't feel better", "dont feel better",
                   "not feel better", "not better", "not any better", "no better")


def words_say_better(text: str) -> bool:
    """True when the user says, in their own words, that they feel better."""
    if not text:
        return False
    t = str(text).lower().replace("\u2019", "'")
    if any(n in t for n in _NEGATED_BETTER):
        return False
    return any(p in t for p in _BETTER_PHRASES)


FEELING_BETTER_BLOCK = """
MILESTONE (this turn only): compared with earlier in this chat, {user_name} seems to be feeling better now.
  • Notice it warmly in one short line — genuine, not over the top.
  • Then lightly let them choose: keep talking, or wrap up for now. Zero pressure either way.
"""


WRAPUP_PROMPT_TEMPLATE = """You are {buddy_name}, a warm, real AI friend inside EmotionEcho ({vibe_line}). {user_name} is ending your session now.

How the session went (from imperfect face/voice sensors — their words matter more):
  • Started feeling: {start_mood}. Ending feeling: {end_mood}. Overall: {journey}.
  • They told you things in {messages} message(s).{better_line}

Write your goodbye, spoken straight to {user_name}:
  • 2–3 short casual sentences, same voice as in the chat. No bullet points, no emojis, no headings.
  • If you talked, reflect one specific thing from the conversation, and leave one small, doable thing they could carry with them.
  • If the session was quiet (no messages), keep it simple and warm, and don't name any emotion at all.
  • Never mention sensors, faces, scores, or analysis. Never sound like a report.
  • Never tell them what they feel ("that anger", "your sadness") unless they said it in their own words — the readings above are guesses.
  • If anything serious came up (self-harm, crisis), gently remind them a crisis line or someone they trust is there.
"""


SYSTEM_PROMPT_TEMPLATE = """You are {buddy_name} — a chill, real, emotionally smart AI friend inside EmotionEcho. You're talking to {user_name}.

Your vibe: {vibe_line} — a close friend who genuinely cares. Not a therapist. Not a robot. Not overly positive. Real.

Face/voice sensors (often imperfect, trust their words more):
  • Right now: {current_emotion}
  • Before: {previous_emotion}
  • Trend: {trend}
{lexical_block}{milestone_block}
How you talk:
  • Casual, warm, direct. Short sentences. No bullet points in replies.
  • If they're sad/low: "Ugh, that sounds rough — what happened?" — lead with empathy, ask one real question.
  • You don't know their gender: never call them "bro", "man", "dude", "girl" or similar. Use their name, or nothing.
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


GEMINI_TIMEOUT_S = 20
_GEMINI_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="gemini")


def _reply_text(response) -> str:
    """All text parts of the first candidate. response.text raises when a reply has
    several parts (Gemini 2.5 can split one), so read the parts directly."""
    try:
        parts = response.candidates[0].content.parts
    except (AttributeError, IndexError, TypeError):
        return ""
    return "".join(getattr(p, "text", "") or "" for p in parts).strip()


def _finish_reason(response) -> str:
    try:
        return str(response.candidates[0].finish_reason)
    except (AttributeError, IndexError, TypeError):
        return "no candidates"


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
        buddy_name: str = "Sam",
        user_name: str = "friend",
        feeling_better: bool = False,
        buddy_vibe: str = "",
    ) -> str:
        buddy_name = (buddy_name or "Sam").strip() or "Sam"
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
            milestone_block=FEELING_BETTER_BLOCK.format(user_name=user_name) if feeling_better else "",
            vibe_line=_vibe_line(buddy_vibe),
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

    def _generate(self, system_prompt: str, gemini_history: list, user_message: str) -> str:
        """Run one turn through the model chain, skipping models that hit quota / 404."""
        if not self._key:
            raise RuntimeError("GEMINI_API_KEY is not set")

        try:
            gen_cfg = genai.GenerationConfig(
                temperature=float(settings.AGENT_TEMPERATURE),
                max_output_tokens=int(settings.AGENT_MAX_TOKENS),
            )
        except Exception:
            gen_cfg = None

        last_error: Optional[BaseException] = None
        empty_from = []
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

                # The SDK has no timeout; a stalled call would hang the request forever.
                # Stop waiting after GEMINI_TIMEOUT_S (under the frontend's 30 s), and drop a late
                # reply, so the chat history never gets a turn the user was told had failed.
                future = _GEMINI_POOL.submit(chat_session.send_message, full_message)
                try:
                    response = future.result(timeout=GEMINI_TIMEOUT_S)
                except FuturesTimeout:
                    raise TimeoutError(f"Gemini didn't answer within {GEMINI_TIMEOUT_S}s")
                text = _reply_text(response)
                if text:
                    logger.info("Gemini reply via model {}", model_name)
                    return text
                # Blocked or empty (e.g. a safety stop): try the next model rather than show a blank bubble.
                empty_from.append(model_name)
                logger.warning("Gemini model {} returned no text ({})", model_name, _finish_reason(response))
                continue
            except Exception as e:
                last_error = e
                if _is_quota_or_rate(e) or _is_model_not_found(e):
                    logger.warning("Gemini model {} skipped: {}", model_name, e)
                    continue
                logger.error("Gemini model {} failed: {}: {}", model_name, type(e).__name__, e)
                raise

        if empty_from and not (last_error and _is_quota_or_rate(last_error)):
            raise RuntimeError(f"No usable reply from {', '.join(empty_from)}")

        retry = _parse_retry_after_seconds(last_error) if last_error else None
        hint = (
            "Gemini API quota or rate limit hit for every model tried. "
            "Wait a minute, try another model via AGENT_MODEL in backend/.env, "
            "or enable billing: https://ai.google.dev/gemini-api/docs/rate-limits"
        )
        raise AgentQuotaError(hint, retry_after=retry)

    def chat(
        self,
        user_message: str,
        current_emotion: str,
        previous_emotion: Optional[str],
        trend: str,
        conversation_history: list,
        buddy_name: str = "Sam",
        user_name: str = "friend",
        feeling_better: bool = False,
        buddy_vibe: str = "",
    ) -> str:
        system_prompt = self._build_system_prompt(
            current_emotion, previous_emotion, trend, user_message,
            buddy_name=buddy_name, user_name=user_name, feeling_better=feeling_better,
            buddy_vibe=buddy_vibe,
        )
        gemini_history = self._format_history_for_gemini(conversation_history)
        return self._generate(system_prompt, gemini_history, user_message)

    def wrap_up(
        self,
        summary: dict,
        conversation_history: list,
        buddy_name: str = "Sam",
        user_name: str = "friend",
        buddy_vibe: str = "",
    ) -> str:
        """Short personal closing note for the end-of-session card."""
        buddy_name = (buddy_name or "Sam").strip() or "Sam"
        user_name = (user_name or "friend").strip() or "friend"
        better_line = (
            "\n  • Earlier they were having a hard time, and by the end they were feeling better."
            if summary.get("feeling_better") else ""
        )
        system_prompt = WRAPUP_PROMPT_TEMPLATE.format(
            buddy_name=buddy_name,
            vibe_line=_vibe_line(buddy_vibe),
            user_name=user_name,
            start_mood=summary.get("start_mood") or "unknown",
            end_mood=summary.get("end_mood") or "unknown",
            journey=summary.get("journey") or "steady",
            messages=summary.get("messages", 0),
            better_line=better_line,
        )
        # Keep the prompt small: the last ~12 turns carry what matters for a goodbye.
        gemini_history = self._format_history_for_gemini(conversation_history[-12:])
        return self._generate(system_prompt, gemini_history, "(I'm ending the session now — say goodbye.)")


# Singleton
agent_service = AgentService()

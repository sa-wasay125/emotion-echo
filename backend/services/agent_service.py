"""
Agent Service — EmotionEcho
Google Gemini over its REST API (httpx); races a backup model when one is slow, skips ones out of quota.
"""

import base64
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import httpx
import os
import re
from typing import List, Optional

from loguru import logger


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
    return ("404" in s or "notfound" in s) and ("not found" in s or "no longer available" in s)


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
        # Backups when the main model is overloaded (503) or out of quota. Measured Dec 2026:
        # 3.1-flash-lite replies in ~2-3 s; retired models (2.0, 1.5, 2.5-lite) are gone.
        "gemini-3.1-flash-lite",
        "gemini-flash-lite-latest",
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


# Low mood: listen the way a good therapist does, without claiming to be one.
SUPPORT_BLOCK = """
SUPPORT MODE: {user_name} seems to be having a hard time. (If their own words clearly say they're fine, ignore this.)
Listen the way a skilled, gentle therapist would, in your own everyday words:
  • First, make them feel heard: say back the specific thing they told you and why it makes sense to feel that way. Don't rush to fix it, cheer them up or find a bright side.
  • Then do ONE of these, whichever fits what they just said:
      – ask one gentle open question that goes a little deeper (what's been heaviest, when it started, what they needed in that moment);
      – if they're being hard on themselves, kindly question it: what would they say to a friend in the same spot?
      – if they're overwhelmed or panicky, do one small thing together right now, like one slow breath or naming three things they can see;
      – if they've already talked it through or ask what to do, help them pick one tiny next step.
  • Build on what they said earlier. Don't ask something they've already answered, and don't ask a question every single time.
  • No clinical words, diagnosis or medication advice. Never claim to be a therapist or human; if they ask, be honest that you're an AI friend.
  • If it has gone on for weeks or is hurting their daily life, gently mention, once, that a real therapist or someone they trust could help too.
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

Your vibe: {vibe_line} — a close friend who genuinely cares, and a really good listener. Not a robot. Not overly positive. Real.

Face/voice sensors (often imperfect, trust their words more):
  • Right now: {current_emotion}
  • Before: {previous_emotion}
  • Trend: {trend}
{lexical_block}{milestone_block}{support_block}
How you talk:
  • Casual, warm, direct. Short sentences. No bullet points in replies.
  • React out loud like a real person, with stretched-out feeling words that fit the moment:
      sad or tender: "Awww", "Ohhh", "Ughhh", "Oof", now and then "Alas"; good news: "WOWWW", "Yayyy", "Ohhh nice"; thinking: "Hmmm".
      Usually one, at the start, and a different one from your last message. Skip it when it would feel forced.
      Never use one when they mention self-harm, a death, abuse or an emergency: be plain, steady and kind.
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
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"


class _SkipModel(RuntimeError):
    """This model can't serve the request (quota, retired): try the next one."""


PER_MODEL_TIMEOUT_S = 9   # a stalled model hands over to the next one instead of eating the whole wait


def _gemini_post(model_name: str, body: dict, key: str) -> dict:
    """One generateContent call over REST (the installed SDK can't set a thinking budget,
    and has no timeout). Raises _SkipModel when this model can't serve it right now
    (quota, retired, overloaded, stalled) so the caller tries the next one."""
    try:
        r = httpx.post(GEMINI_URL.format(model_name), json=body,
                       headers={"x-goog-api-key": key}, timeout=PER_MODEL_TIMEOUT_S)
        if r.status_code == 400 and "thinkingConfig" in body.get("generationConfig", {}):
            # Some models reject a thinking budget (often with a generic "invalid argument"):
            # same request without it.
            cfg = {k: v for k, v in body.get("generationConfig", {}).items() if k != "thinkingConfig"}
            r = httpx.post(GEMINI_URL.format(model_name), json={**body, "generationConfig": cfg},
                           headers={"x-goog-api-key": key}, timeout=PER_MODEL_TIMEOUT_S)
    except httpx.TimeoutException:
        raise _SkipModel(f"{model_name} didn't answer within {PER_MODEL_TIMEOUT_S}s")
    except httpx.TransportError as e:
        raise _SkipModel(f"network: {type(e).__name__}")
    if r.status_code == 200:
        return r.json()
    msg = f"{r.status_code} {r.text[:300]}"
    m = re.search(r'"retryDelay":\s*"(\d+)', r.text)
    if m:
        msg += f" retry in {m.group(1)}s"
    if r.status_code in (404, 429, 500, 503, 504):
        raise _SkipModel(msg)
    raise RuntimeError(msg)


def _rest_text(data: dict) -> str:
    """All non-thought text parts of the first candidate (a reply can come in several parts)."""
    try:
        parts = data["candidates"][0]["content"].get("parts") or []
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""
    return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()


def _rest_finish(data: dict) -> str:
    try:
        return str(data["candidates"][0].get("finishReason"))
    except (KeyError, IndexError, TypeError, AttributeError):
        return "no candidates"


HEDGE_AFTER_S = 2.5   # no answer by then: also ask the next model, take whichever answers first
_GEMINI_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="gemini")


def _run_chain(body: dict, key: str, what: str = "reply") -> str:
    """Send one request down the model chain, with hedging and an overall deadline.

    Gemini models are sometimes overloaded (503) or stall for many seconds. Rather than
    wait each one out in turn, a model that hasn't answered within HEDGE_AFTER_S is
    raced against the next one. Returns the first non-empty text.
    Raises TimeoutError (deadline), AgentQuotaError (every model out of quota) or
    RuntimeError (busy / blocked)."""
    chain = _model_chain()
    deadline = time.monotonic() + GEMINI_TIMEOUT_S
    pending = {}
    nxt = 0
    last_error: Optional[BaseException] = None
    empty_from = []

    def launch():
        nonlocal nxt
        m = chain[nxt]
        nxt += 1
        pending[_GEMINI_POOL.submit(_gemini_post, m, body, key)] = m

    launch()
    while pending:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        done, _ = wait(list(pending), timeout=min(remaining, HEDGE_AFTER_S) if nxt < len(chain) else remaining,
                       return_when=FIRST_COMPLETED)
        if not done:
            if nxt < len(chain):
                logger.info("Gemini {}: {} is slow, also asking {}", what, list(pending.values()), chain[nxt])
                launch()
            continue
        for f in done:
            m = pending.pop(f)
            try:
                data = f.result()
            except Exception as e:   # one model failing must not sink the turn while others can answer
                last_error = e
                logger.warning("Gemini {}: model {} skipped: {}: {}", what, m, type(e).__name__, str(e)[:160])
                continue
            text = _rest_text(data)
            if text:
                logger.info("Gemini {} via model {}", what, m)
                return text
            # Blocked or empty (e.g. a safety stop): try the next model rather than show a blank bubble.
            empty_from.append(m)
            logger.warning("Gemini {}: model {} returned no text ({})", what, m, _rest_finish(data))
        if not pending and nxt < len(chain):
            launch()

    if time.monotonic() >= deadline:
        raise TimeoutError(f"Gemini didn't answer within {GEMINI_TIMEOUT_S}s")
    if last_error and _is_quota_or_rate(last_error):
        raise AgentQuotaError(
            "Gemini API quota or rate limit hit for every model tried. Wait a minute, "
            "try another model via AGENT_MODEL in backend/.env, or enable billing: "
            "https://ai.google.dev/gemini-api/docs/rate-limits",
            retry_after=_parse_retry_after_seconds(last_error),
        )
    if empty_from:
        raise RuntimeError(f"No usable {what} from {', '.join(empty_from)}")
    raise RuntimeError(f"Every Gemini model is busy: {last_error}")


class AgentService:
    def __init__(self):
        self._key = _get_api_key()

        if self._key:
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
        support: bool = False,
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
            support_block=SUPPORT_BLOCK.format(user_name=user_name) if support else "",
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
        contents = [
            {"role": h["role"], "parts": [{"text": str(p)} for p in h.get("parts", [])]}
            for h in gemini_history
        ]
        contents.append({"role": "user", "parts": [{"text": user_message}]})
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": float(settings.AGENT_TEMPERATURE),
                "maxOutputTokens": int(settings.AGENT_MAX_TOKENS),
                # A small, fixed thinking budget: full thinking made replies take 2-8 s and could
                # use up the token limit, leaving an empty or cut-off reply.
                "thinkingConfig": {"thinkingBudget": int(settings.AGENT_THINKING_BUDGET)},
            },
        }
        return _run_chain(body, self._key, "reply")

    def transcribe(self, audio: bytes, mime_type: str = "audio/wav") -> str:
        """Speech to text with Gemini (call mode). Returns "" when nothing was said."""
        if not self._key:
            raise RuntimeError("Gemini is not configured")
        body = {
            "contents": [{"parts": [
                {"text": "This is one turn of a voice call, recorded on a laptop microphone. Transcribe exactly "
                         "what the main speaker says: the person talking directly into the microphone, the "
                         "loudest and clearest voice. Ignore background conversations, other people in the "
                         "room, TV, music and echo. Write it in the language spoken. Return only the words, "
                         "with normal punctuation. No quotes, labels or descriptions. If the main speaker "
                         "says nothing clear (only background voices or noise), return an empty response."},
                {"inline_data": {"mime_type": mime_type, "data": base64.b64encode(audio).decode()}},
            ]}],
            # Transcription needs no reasoning; thinking off keeps it ~2 s.
            "generationConfig": {"temperature": 0, "maxOutputTokens": 400, "thinkingConfig": {"thinkingBudget": 0}},
        }
        return _run_chain(body, self._key, "transcript").strip('"')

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
        support: bool = False,
    ) -> str:
        system_prompt = self._build_system_prompt(
            current_emotion, previous_emotion, trend, user_message,
            buddy_name=buddy_name, user_name=user_name, feeling_better=feeling_better,
            buddy_vibe=buddy_vibe, support=support,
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

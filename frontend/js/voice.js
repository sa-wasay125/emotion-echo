/**
 * EmotionEcho — Voice Service (Day 6)
 * Text-to-speech via the Web Speech API so Sam speaks replies out loud.
 *
 * Lip-sync: speak() fires onStart/onEnd callbacks so the avatar's mouth
 * animates with the actual audio instead of a fixed timer.
 *
 * Phones: speech must be unlocked by a tap (unlock()), Android's speech engine treats
 * pause() as cancel (so the desktop keep-alive is off there), and onend sometimes never
 * fires, so a watchdog ends the turn. Bluetooth: the page never holds the mic while the
 * buddy talks (app.js), or Android would cut this voice off.
 */

const voice = (() => {
  const supported =
    typeof window !== 'undefined' &&
    'speechSynthesis' in window &&
    typeof window.SpeechSynthesisUtterance !== 'undefined';

  const STORAGE_KEY = 'ee_voice_enabled';
  // Default ON; remembered across sessions.
  let enabled = localStorage.getItem(STORAGE_KEY) !== '0';
  let chosen = null;
  let keepAlive = null;
  let watchdog = null;
  let current = 0;   // token of the utterance that owns the avatar's mouth
  let speaking = false;
  const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent)
    || (navigator.maxTouchPoints > 1 && /Macintosh/.test(navigator.userAgent));

  /* ── Voice selection ──────────────────────────────────────────── */
  function pickVoice() {
    if (!supported) return null;
    const voices = window.speechSynthesis.getVoices() || [];
    if (!voices.length) return null;

    const en = voices.filter(v => /^en([-_]|$)/i.test(v.lang));
    const pool = en.length ? en : voices;

    // Prefer warmer / higher-quality voices when present.
    const prefer = [
      'Google US English', 'Google UK English Female', 'Google UK English Male',
      'Microsoft Aria', 'Microsoft Jenny', 'Microsoft Zira',
      'Samantha', 'Natural',
    ];
    for (const name of prefer) {
      const m = pool.find(v => v.name && v.name.includes(name));
      if (m) return m;
    }
    // Phones: an on-device voice works offline and starts at once; network voices can
    // stay silent there. Desktop: cloud/natural voices (localService === false) sound better.
    const us = pool.filter(v => /en[-_]US/i.test(v.lang));
    if (isMobile) return us.find(v => v.localService) || pool.find(v => v.localService) || us[0] || pool[0];
    return pool.find(v => v.localService === false) || pool[0];
  }

  function ensureVoice() {
    if (!chosen) chosen = pickVoice();
    return chosen;
  }

  if (supported) {
    chosen = pickVoice();
    // Voices load asynchronously in most browsers.
    window.speechSynthesis.onvoiceschanged = () => { chosen = pickVoice(); };
  }

  /* ── Text cleanup (strip emoji + markdown so TTS reads cleanly) ─ */
  function clean(text) {
    let s = String(text == null ? '' : text);
    try { s = s.replace(/\p{Extended_Pictographic}/gu, ''); } catch (_) { /* older engines */ }
    return s
      .replace(/[*_`#>~|]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }

  /* ── Chrome cuts off utterances >~15s; nudge it to keep going. ── */
  function startKeepAlive() {
    stopKeepAlive();
    if (isMobile) return;   // Android treats pause() as cancel: it would cut the voice off
    keepAlive = setInterval(() => {
      if (!supported || !window.speechSynthesis.speaking) { stopKeepAlive(); return; }
      try { window.speechSynthesis.pause(); window.speechSynthesis.resume(); } catch (_) {}
    }, 9000);
  }
  function stopKeepAlive() {
    if (keepAlive) { clearInterval(keepAlive); keepAlive = null; }
  }

  function cancel() {
    stopKeepAlive();
    clearTimeout(watchdog);
    speaking = false;
    if (supported) { try { window.speechSynthesis.cancel(); } catch (_) {} }
  }

  /**
   * Speak text aloud. Returns true if it will speak, false otherwise
   * (muted / unsupported / empty) so the caller can run a visual fallback.
   */
  function speak(text, opts = {}) {
    const { onStart, onEnd } = opts;
    if (!supported || !enabled) return false;
    const say = clean(text);
    if (!say) return false;

    cancel(); // interrupt anything currently playing

    const u = new SpeechSynthesisUtterance(say);
    const v = ensureVoice();
    if (v) { u.voice = v; u.lang = v.lang; }
    u.rate = 1.02;
    u.pitch = 1.05;
    u.volume = 1;

    // cancel() above makes the *previous* utterance fire onerror('interrupted')
    // asynchronously; only the current utterance may end the talking animation.
    const myToken = ++current;
    let ended = false;
    const finish = () => {
      if (ended) return;
      ended = true;
      if (myToken !== current) return;
      speaking = false;
      clearTimeout(watchdog);
      stopKeepAlive();
      if (typeof onEnd === 'function') onEnd();
    };
    u.onend = finish;
    u.onerror = finish;
    // Some phones never fire onend: don't let a call hang waiting for it. Generous, as
    // ~13 characters a second is slow speech; anything longer is surely over.
    clearTimeout(watchdog);
    watchdog = setTimeout(() => {
      if (window.speechSynthesis.speaking && performance.now() - startedAt < 60000) {
        watchdog = setTimeout(finish, 4000); return;   // still talking: one more grace period
      }
      finish();
    }, 3000 + say.length * 75);
    const startedAt = performance.now();
    speaking = true;

    try { window.speechSynthesis.resume(); } catch (_) {}
    window.speechSynthesis.speak(u);
    startKeepAlive();

    // Optimistic start (onstart can lag); Avatar.startTalking is idempotent.
    if (typeof onStart === 'function') onStart();
    return true;
  }

  /** Call inside a tap: phones only allow speech that a user gesture started. */
  function unlock() {
    if (!supported) return;
    try {
      const u = new SpeechSynthesisUtterance(' ');
      u.volume = 0;
      window.speechSynthesis.speak(u);
    } catch (_) {}
  }

  function setEnabled(on) {
    enabled = !!on;
    localStorage.setItem(STORAGE_KEY, enabled ? '1' : '0');
    if (!enabled) cancel();
    return enabled;
  }
  function toggle() { return setEnabled(!enabled); }

  return {
    get supported() { return supported; },
    get enabled() { return enabled; },
    get speaking() { return speaking; },
    get isMobile() { return isMobile; },
    speak,
    unlock,
    cancel,
    setEnabled,
    toggle,
  };
})();

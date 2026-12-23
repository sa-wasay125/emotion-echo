/**
 * EmotionEcho — Voice Service
 * Each buddy speaks in their own Murf voice: the server makes the audio (POST /chat/speak)
 * and it plays here. If that's slow, down or not set up, the device's own voice (Web
 * Speech API) says the line instead, so a call never goes silent.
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
  const deviceSupported =
    typeof window !== 'undefined' &&
    'speechSynthesis' in window &&
    typeof window.SpeechSynthesisUtterance !== 'undefined';

  const supported = typeof Audio !== 'undefined' || deviceSupported;

  // One player for the whole visit: phones only let audio start by itself on an element
  // that a tap has already played (unlock()).
  const player = typeof Audio !== 'undefined' ? new Audio() : null;
  const SILENCE = 'data:audio/wav;base64,UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAAAAA==';
  const CLIP_TIMEOUT_MS = 12000;   // per try; making a clip takes about a third of its length
  const RETRY_AFTER_MS = 15000;
  let buddyVoiceOffUntil = 0;   // after a failure, use the device voice for a while
  let request = null;           // AbortController of the line being fetched
  let clipUrl = null;
  let finishCurrent = null;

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
    if (!deviceSupported) return null;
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

  if (deviceSupported) {
    chosen = pickVoice();
    // Voices load asynchronously in most browsers.
    window.speechSynthesis.onvoiceschanged = () => { chosen = pickVoice(); };
  }

  /* ── "AWWW" reads well on screen but gets spelled out letter by letter: say "Aww". ── */
  const SOUNDS = [
    [/\baw{2,}\b/gi, 'aww'], [/\bwo+w+\b/gi, 'wow'], [/\bya+y+\b/gi, 'yay'], [/\bu+gh+\b/gi, 'ugh'],
    [/\bhm{2,}\b/gi, 'hmm'], [/\bo+h{2,}\b/gi, 'oh'], [/\bo{2,}f+\b/gi, 'oof'], [/\bala+s+\b/gi, 'alas'],
  ];
  function sayable(text) {
    return SOUNDS.reduce((t, [re, word]) => t.replace(re, m =>
      m[0] === m[0].toUpperCase() ? word[0].toUpperCase() + word.slice(1) : word), text);
  }

  /** Sentence-sized pieces: short enough to be made quickly, long enough to sound natural. */
  function pieces(text) {
    const out = [];
    for (const m of text.match(/.+?(?:[.!?…]+["'”’)]*(?=\s|$)|$)/g) || [text]) {
      const part = m.trim();
      if (!part) continue;
      const last = out.length - 1;
      if (last >= 0 && out[last].length < (last === 0 ? 30 : 70)) out[last] += ' ' + part;
      else out.push(part);
    }
    return out;
  }

  /* ── Text cleanup (strip emoji + markdown so TTS reads cleanly) ─ */
  function clean(text) {
    let s = String(text == null ? '' : text);
    try { s = s.replace(/\p{Extended_Pictographic}/gu, ''); } catch (_) { /* older engines */ }
    return sayable(s)
      .replace(/[*_`#>~|]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }

  /* ── Chrome cuts off utterances >~15s; nudge it to keep going. ── */
  function startKeepAlive() {
    stopKeepAlive();
    if (isMobile) return;   // Android treats pause() as cancel: it would cut the voice off
    keepAlive = setInterval(() => {
      if (!deviceSupported || !window.speechSynthesis.speaking) { stopKeepAlive(); return; }
      try { window.speechSynthesis.pause(); window.speechSynthesis.resume(); } catch (_) {}
    }, 9000);
  }
  function stopKeepAlive() {
    if (keepAlive) { clearInterval(keepAlive); keepAlive = null; }
  }

  function stopAudio() {
    stopKeepAlive();
    clearTimeout(watchdog);
    speaking = false;
    if (request) { request.abort(); request = null; }
    if (player) { player.onended = player.onerror = null; player.pause(); }
    if (clipUrl) { URL.revokeObjectURL(clipUrl); clipUrl = null; }
    if (deviceSupported) { try { window.speechSynthesis.cancel(); } catch (_) {} }
  }

  /** Stop talking now. The interrupted line still reports onEnd, just after. */
  function cancel() {
    const finish = finishCurrent;
    stopAudio();
    if (finish) setTimeout(finish, 0);
  }

  /**
   * Speak text aloud. Returns true if it will speak, false otherwise
   * (muted / unsupported / empty) so the caller can run a visual fallback.
   * onStart fires when sound actually starts, onEnd when it's over (or interrupted).
   */
  function speak(text, opts = {}) {
    const { onStart, onEnd } = opts;
    if (!supported || !enabled) return false;
    const say = clean(text);
    if (!say) return false;

    stopAudio(); // interrupt anything currently playing
    const myToken = ++current;   // the interrupted line may no longer end the animation
    speaking = true;
    const line = {
      live: () => myToken === current && speaking,
      start: () => { if (typeof onStart === 'function') onStart(); },
      finish: () => {
        if (myToken !== current || finishCurrent !== line.finish) return;
        finishCurrent = null;
        stopAudio();
        if (typeof onEnd === 'function') onEnd();
      },
    };
    finishCurrent = line.finish;

    if (player && performance.now() >= buddyVoiceOffUntil) {
      speakAsBuddy(say, line).catch(err => {
        if (!line.live()) return;   // cancelled meanwhile
        console.warn('Buddy voice unavailable, using the device voice:', err.message);
        buddyVoiceOffUntil = performance.now() + RETRY_AFTER_MS;
        speakOnDevice(err.unsaid || say, line);   // only what hasn't been said yet
      });
    } else speakOnDevice(say, line);
    return true;
  }

  /** One piece of a line as audio; a failed or stalled try is repeated once. */
  async function fetchClip(text, stop) {
    for (let attempt = 1; ; attempt++) {
      const ctl = new AbortController();
      const abort = () => ctl.abort();
      stop.addEventListener('abort', abort);
      const timer = setTimeout(abort, CLIP_TIMEOUT_MS);
      try {
        const resp = await fetch(CONFIG.API_BASE + CONFIG.ENDPOINTS.chatSpeak, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ buddy_id: currentBuddy().id, text }),
          signal: ctl.signal,
        });
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        return await resp.blob();
      } catch (err) {
        if (stop.aborted || attempt >= 2) throw err;
      } finally {
        clearTimeout(timer);
        stop.removeEventListener('abort', abort);
      }
      await new Promise(r => setTimeout(r, 300));
    }
  }

  function playClip(clip, line) {
    return new Promise((resolve, reject) => {
      if (clipUrl) URL.revokeObjectURL(clipUrl);
      clipUrl = URL.createObjectURL(clip);
      const over = () => { clearTimeout(watchdog); resolve(); };
      player.onended = over;
      player.onerror = () => { clearTimeout(watchdog); reject(new Error('clip would not play')); };
      player.src = clipUrl;
      player.play().then(() => {
        if (!line.live()) return;
        line.start();
        // Safety net if a phone pauses the clip and never reports the end.
        const left = Number.isFinite(player.duration) ? player.duration : 20;
        clearTimeout(watchdog);
        if (!player.ended) watchdog = setTimeout(over, left * 1000 + 3000);
      }).catch(reject);
    });
  }

  /**
   * The buddy's Murf voice, a piece at a time: the first starts quickly and the next is made
   * while it plays. (A whole reply can take 15 s to make.) Rejects if a piece can't be had;
   * err.unsaid is what's left, for the device voice.
   */
  async function speakAsBuddy(say, line) {
    const ctl = request = new AbortController();
    const parts = pieces(say);
    const get = i => {
      if (i >= parts.length) return null;
      const p = fetchClip(parts[i], ctl.signal);
      p.catch(() => {});   // handled when its turn comes
      return p;
    };
    let next = get(0);
    for (let i = 0; i < parts.length; i++) {
      try {
        const clip = await next;
        if (!line.live() || request !== ctl) return;
        next = get(i + 1);
        await playClip(clip, line);
      } catch (err) {
        const e = new Error(err.message);
        e.unsaid = parts.slice(i).join(' ');
        throw e;
      }
      if (!line.live() || request !== ctl) return;
    }
    line.finish();
  }

  /** The device's own voice (Web Speech API). */
  function speakOnDevice(say, line) {
    if (!deviceSupported) { line.finish(); return; }
    const u = new SpeechSynthesisUtterance(say);
    const v = ensureVoice();
    if (v) { u.voice = v; u.lang = v.lang; }
    u.rate = 1.02;
    u.pitch = 1.05;
    u.volume = 1;
    u.onend = line.finish;
    u.onerror = line.finish;
    // Some phones never fire onend: don't let a call hang waiting for it. Generous, as
    // ~13 characters a second is slow speech; anything longer is surely over.
    const startedAt = performance.now();
    const check = () => {
      if (window.speechSynthesis.speaking && performance.now() - startedAt < 60000) {
        watchdog = setTimeout(line.finish, 4000); return;   // still talking: one more grace period
      }
      line.finish();
    };
    watchdog = setTimeout(check, 3000 + say.length * 75);

    try { window.speechSynthesis.resume(); } catch (_) {}
    window.speechSynthesis.speak(u);
    startKeepAlive();
    line.start();   // optimistic (onstart can lag); Avatar.startTalking is idempotent
  }

  /** Call inside a tap: phones only allow sound that a user gesture started. */
  function unlock() {
    if (player) {
      player.src = SILENCE;
      player.play().catch(() => {});
    }
    if (!deviceSupported) return;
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

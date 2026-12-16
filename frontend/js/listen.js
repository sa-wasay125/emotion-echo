/**
 * EmotionEcho — Call mode listening.
 * Records from the mic picked in setup (Devices), finds where speech starts and stops by
 * its loudness against the room's background level, and hands back each spoken turn as a
 * 16 kHz WAV. The server transcribes it with Gemini (POST /chat/voice).
 * app.js pauses listening while the buddy is thinking or talking, so it never hears itself.
 *
 * Two ways to take a turn:
 *  - tap-to-talk (default, start({ manual: true })): recording starts at the tap and ends
 *    when the user taps again (or lets go of Space). Tested live in a room where other
 *    people were talking as loudly as the user: no loudness rule could tell when the user
 *    had finished, so the user decides. Other people talking can't start or end a turn.
 *  - hands-free (start()): a turn starts whenever someone speaks. Fine in a quiet room,
 *    but tested live it answers other people in a shared one.
 */
const listener = (() => {
  const AC = window.AudioContext || window.webkitAudioContext;
  const TARGET_SR = 16000;
  const END_OF_TURN_MS = 1000;   // this much quiet after speech ends the turn
  const MIN_SPEECH_MS = 300;     // shorter blips (a cough, a click) are ignored
  const ONSET_MS = 200;          // speech must stay loud this long before a turn starts
  const MAX_TURN_MS = 20000;     // hard stop for one turn
  const PRE_ROLL_MS = 500;       // keep audio from just before speech began
  const ECHO_GUARD_MS = 450;     // ignore the room's echo right after the buddy stops talking
  const FLOOR_WINDOW = 40;       // ~2 s of frame levels for the background estimate

  let ctx = null, stream = null, src = null, proc = null;
  let wanted = false;
  let chunks = [], preRoll = [], speaking = false, speechMs = 0, quietMs = 0, turnMs = 0;
  let levels = [];               // recent frame levels (RMS), for the background estimate
  let onsetMs = 0, voiceLevel = 0, guardMs = 0;
  let manual = false, waitMs = 0;
  const NO_SPEECH_MS = 10000;    // tap-to-talk: give up if nothing is said for this long
  const MANUAL_MAX_MS = 60000;   // tap-to-talk: longest turn
  let silentMs = 0, warnedSilent = false;
  let handlers = { onLevel: () => {}, onSpeechStart: () => {}, onFinal: () => {}, onError: () => {}, onSilentMic: () => {}, onBlip: () => {} };

  // The mic is opened once and shared: warm() at the start of a call and a quick first tap
  // used to open it twice, leaving a second stream feeding the same recording.
  let opening = null;
  function open() {
    if (ctx) return Promise.resolve();
    if (!opening) {
      const myOpen = opening = (async () => {
        const s = await Devices.open({ video: false, audio: true });
        if (opening !== myOpen) { s.getTracks().forEach(t => t.stop()); return; }   // released meanwhile
        stream = s;
        ctx = new AC();
        src = ctx.createMediaStreamSource(stream);
        proc = ctx.createScriptProcessor(2048, 1, 1);
        proc.onaudioprocess = onAudio;
        src.connect(proc);
        proc.connect(ctx.destination);   // required for the node to run; it outputs silence
      })().finally(() => { if (opening === myOpen) opening = null; });
    }
    return opening;
  }

  function close() {
    opening = null;
    try { proc && proc.disconnect(); src && src.disconnect(); } catch {}
    if (stream) stream.getTracks().forEach(t => t.stop());
    if (ctx) ctx.close().catch(() => {});
    ctx = stream = src = proc = null;
  }

  function resetTurn() { chunks = []; speaking = false; speechMs = 0; quietMs = 0; turnMs = 0; onsetMs = 0; voiceLevel = 0; waitMs = 0; }

  /** Hand the recorded turn over (or drop it if nothing was really said). */
  function endTurn() {
    const enough = speechMs >= MIN_SPEECH_MS;
    const wav = enough ? toWav(chunks, ctx.sampleRate) : null;
    resetTurn();
    wanted = false;
    if (wav) handlers.onFinal(wav); else handlers.onBlip();
  }

  /** Background level: a low percentile of the last ~2 s. Keeps tracking while people
   *  talk nearby, so steady chatter or a fan raises the bar instead of starting turns. */
  function floor() {
    if (levels.length < 5) return 0.004;
    const v = levels.slice().sort((a, b) => a - b);
    return v[Math.floor(v.length * 0.2)];
  }

  function onAudio(e) {
    const input = e.inputBuffer.getChannelData(0);
    e.outputBuffer.getChannelData(0).fill(0);   // this node feeds the speakers: keep it silent
    if (!wanted) return;
    const frame = new Float32Array(input);
    const ms = (frame.length / ctx.sampleRate) * 1000;
    let sum = 0;
    for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
    const rms = Math.sqrt(sum / frame.length);
    handlers.onLevel(Math.min(1, rms * 12));

    levels.push(rms);
    if (levels.length > FLOOR_WINDOW) levels.shift();
    if (guardMs > 0) { guardMs -= ms; preRoll = []; return; }

    if (manual) {
      // Tap-to-talk: everything from the tap is the turn.
      const thr = Math.max(0.012, floor() * 3.5);
      const loud = rms > Math.max(thr, voiceLevel * 0.18);
      chunks.push(frame);
      turnMs += ms;
      if (loud) { speechMs += ms; quietMs = 0; voiceLevel = voiceLevel ? voiceLevel * 0.9 + rms * 0.1 : rms; }
      else quietMs += ms;
      if (speechMs < MIN_SPEECH_MS) {
        waitMs += ms;
        if (waitMs >= NO_SPEECH_MS) endTurn();
        return;
      }
      if (turnMs >= MANUAL_MAX_MS) endTurn();   // forgot to tap: send what we have
      return;
    }

    // Speech: well above the room's background. Once a turn is going, it also ends when the
    // voice falls far below the speaker's own level (others may still be talking further away).
    const thr = Math.max(0.012, floor() * 3.5);
    const loud = speaking ? rms > Math.max(thr, voiceLevel * 0.18) : rms > thr;
    if (speaking && loud) voiceLevel = voiceLevel ? voiceLevel * 0.9 + rms * 0.1 : rms;

    // A mic that delivers pure digital silence for 6 s is likely muted or virtual.
    silentMs = rms < 1e-5 ? silentMs + ms : 0;
    if (silentMs > 6000 && !warnedSilent) { warnedSilent = true; handlers.onSilentMic(); }

    if (!speaking) {
      preRoll.push(frame);
      let kept = preRoll.reduce((n, f) => n + f.length, 0);
      while (kept > ctx.sampleRate * PRE_ROLL_MS / 1000 && preRoll.length > 1) kept -= preRoll.shift().length;
      onsetMs = loud ? onsetMs + ms : 0;
      if (onsetMs >= ONSET_MS) {
        speaking = true;
        speechMs = onsetMs;
        voiceLevel = rms;
        chunks = preRoll.slice();
        preRoll = [];
        handlers.onSpeechStart();
      }
      return;
    }

    chunks.push(frame);
    turnMs += ms;
    if (loud) { speechMs += ms; quietMs = 0; } else { quietMs += ms; }
    if (quietMs >= END_OF_TURN_MS || turnMs >= MAX_TURN_MS) {
      if (speechMs < MIN_SPEECH_MS) { resetTurn(); handlers.onBlip(); return; }   // a cough or tap, not a turn
      const wav = toWav(chunks, ctx.sampleRate);
      resetTurn();
      wanted = false;   // app resumes after the reply
      handlers.onFinal(wav);
    }
  }

  /** Float32 frames at `sr` → 16 kHz mono 16-bit PCM WAV Blob. */
  function toWav(frames, sr) {
    const total = frames.reduce((n, f) => n + f.length, 0);
    const ratio = sr / TARGET_SR;
    const outLen = Math.floor(total / ratio);
    const all = new Float32Array(total);
    let o = 0;
    for (const f of frames) { all.set(f, o); o += f.length; }
    const pcm = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      // Average the samples that fold into this one (simple low-pass while downsampling).
      const a = Math.floor(i * ratio), b = Math.min(total, Math.floor((i + 1) * ratio));
      let s = 0;
      for (let j = a; j < b; j++) s += all[j];
      const v = Math.max(-1, Math.min(1, s / Math.max(1, b - a)));
      pcm[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
    }
    const buf = new ArrayBuffer(44 + pcm.length * 2);
    const dv = new DataView(buf);
    const str = (off, t) => { for (let i = 0; i < t.length; i++) dv.setUint8(off + i, t.charCodeAt(i)); };
    str(0, 'RIFF'); dv.setUint32(4, 36 + pcm.length * 2, true); str(8, 'WAVE');
    str(12, 'fmt '); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
    dv.setUint32(24, TARGET_SR, true); dv.setUint32(28, TARGET_SR * 2, true);
    dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
    str(36, 'data'); dv.setUint32(40, pcm.length * 2, true);
    new Int16Array(buf, 44).set(pcm);
    return new Blob([buf], { type: 'audio/wav' });
  }

  return {
    supported: !!(AC && navigator.mediaDevices && navigator.mediaDevices.getUserMedia),
    on(h) { handlers = { ...handlers, ...h }; },
    async start({ manual: m = false } = {}) {
      resetTurn(); preRoll = [];
      manual = m;
      guardMs = manual ? 0 : ECHO_GUARD_MS;
      wanted = true;
      try {
        await open();
        if (!wanted || !ctx) return;   // released while the mic was opening
        if (ctx.state === 'suspended') await ctx.resume();
      } catch (e) {
        wanted = false;
        handlers.onError("Couldn't use your microphone for the call, so this falls back to typing.");
      }
    },
    stop() { wanted = false; resetTurn(); },
    /** Tap-to-talk: the user tapped again — send what they said now. */
    finish() { if (wanted && manual && ctx) endTurn(); },
    /** Open the mic ahead of the first tap, so the first words aren't lost to start-up. */
    async warm() { try { await open(); } catch {} },
    /** Session over: release the mic entirely. */
    release() { wanted = false; resetTurn(); close(); warnedSilent = false; },
    get listening() { return wanted; },
  };
})();

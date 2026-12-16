/**
 * EmotionEcho — Call mode listening (hands-free).
 * Records from the mic picked in setup (Devices), finds where speech starts and stops by
 * its loudness against the room's background level, and hands back each spoken turn as a
 * 16 kHz WAV (the server transcribes it with Gemini, POST /chat/voice) plus the same audio
 * as samples (the browser reads the tone of your voice from it).
 *
 * The mic and the buddy's voice take turns, like a walkie-talkie: the mic is opened when
 * it's your turn and closed the moment your turn ends, before the buddy speaks. So the
 * buddy never hears itself, and on phones with Bluetooth the buddy's voice isn't cut off
 * (while a page holds the mic, Android switches the headset into phone-call mode, where
 * the phone's speech engine can't be heard).
 *
 * In a room where others talk, a turn can start on someone else's voice; Gemini is told
 * to keep only the main speaker, and finish() lets the user end their turn at once.
 */
const listener = (() => {
  const AC = window.AudioContext || window.webkitAudioContext;
  const TARGET_SR = 16000;
  const END_OF_TURN_MS = 1100;   // this much quiet after speech ends the turn
  const MIN_SPEECH_MS = 300;     // shorter blips (a cough, a click) are ignored
  const ONSET_MS = 200;          // speech must stay loud this long before a turn starts
  const MAX_TURN_MS = 30000;     // hard stop for one turn
  const PRE_ROLL_MS = 500;       // keep audio from just before speech began
  const OPEN_GUARD_MS = 250;     // ignore the click/pop of the mic opening
  const FLOOR_WINDOW = 40;       // ~2 s of frame levels for the background estimate

  let ctx = null, stream = null, src = null, proc = null;
  let wanted = false;
  let chunks = [], preRoll = [], speaking = false, speechMs = 0, quietMs = 0, turnMs = 0;
  let levels = [];               // recent frame levels (RMS), for the background estimate
  let onsetMs = 0, voiceLevel = 0, guardMs = 0;
  let silentMs = 0, warnedSilent = false;
  let closedAt = 0;              // when the mic was last released (Bluetooth needs a moment)

  let handlers = { onLevel: () => {}, onSpeechStart: () => {}, onFinal: () => {}, onError: () => {}, onSilentMic: () => {}, onBlip: () => {} };

  // One open at a time: a second open while the first is pending shares it.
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
    const wasOpen = !!(ctx || opening);
    opening = null;
    try { proc && proc.disconnect(); src && src.disconnect(); } catch {}
    if (stream) stream.getTracks().forEach(t => t.stop());
    if (ctx) ctx.close().catch(() => {});
    ctx = stream = src = proc = null;
    if (wasOpen) closedAt = performance.now();
  }

  function resetTurn() { chunks = []; preRoll = []; speaking = false; speechMs = 0; quietMs = 0; turnMs = 0; onsetMs = 0; voiceLevel = 0; }

  /** Hand the recorded turn over (or drop it if nothing was really said), and free the mic. */
  function endTurn() {
    const enough = speaking && speechMs >= MIN_SPEECH_MS;
    const out = enough ? encode(chunks, ctx.sampleRate) : null;
    resetTurn();
    wanted = false;
    close();
    if (out) handlers.onFinal(out.wav, out.samples); else handlers.onBlip();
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
    if (!wanted || !ctx) return;
    const frame = new Float32Array(input);
    const ms = (frame.length / ctx.sampleRate) * 1000;
    let sum = 0;
    for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
    const rms = Math.sqrt(sum / frame.length);
    handlers.onLevel(Math.min(1, rms * 12));

    levels.push(rms);
    if (levels.length > FLOOR_WINDOW) levels.shift();
    if (guardMs > 0) { guardMs -= ms; return; }

    // A mic that delivers pure digital silence for 6 s is likely muted or virtual.
    silentMs = rms < 1e-5 ? silentMs + ms : 0;
    if (silentMs > 6000 && !warnedSilent) { warnedSilent = true; handlers.onSilentMic(); }

    // Speech: well above the room's background. Once a turn is going, it also ends when the
    // voice falls far below the speaker's own level (others may still be talking further away).
    const thr = Math.max(0.012, floor() * 3.5);
    const loud = speaking ? rms > Math.max(thr, voiceLevel * 0.18) : rms > thr;
    if (speaking && loud) voiceLevel = voiceLevel ? voiceLevel * 0.9 + rms * 0.1 : rms;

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
      if (speechMs < MIN_SPEECH_MS) {   // a cough or tap, not a turn: keep listening
        resetTurn();
        handlers.onBlip(true);
        return;
      }
      endTurn();
    }
  }

  /** Float32 frames at `sr` → 16 kHz mono: a 16-bit PCM WAV Blob and the same samples. */
  function encode(frames, sr) {
    const total = frames.reduce((n, f) => n + f.length, 0);
    const ratio = sr / TARGET_SR;
    const outLen = Math.floor(total / ratio);
    const all = new Float32Array(total);
    let o = 0;
    for (const f of frames) { all.set(f, o); o += f.length; }
    const pcm = new Int16Array(outLen);
    const samples = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      // Average the samples that fold into this one (simple low-pass while downsampling).
      const a = Math.floor(i * ratio), b = Math.min(total, Math.floor((i + 1) * ratio));
      let s = 0;
      for (let j = a; j < b; j++) s += all[j];
      const v = Math.max(-1, Math.min(1, s / Math.max(1, b - a)));
      samples[i] = v;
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
    return { wav: new Blob([buf], { type: 'audio/wav' }), samples };
  }

  return {
    supported: !!(AC && navigator.mediaDevices && navigator.mediaDevices.getUserMedia),
    on(h) { handlers = { ...handlers, ...h }; },
    /** Your turn: open the mic and wait for you to speak. */
    async start() {
      resetTurn();
      levels = [];
      guardMs = OPEN_GUARD_MS;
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
    /** Send what has been said so far now, without waiting for the pause. */
    finish() { if (wanted && ctx && speaking) endTurn(); },
    /** Stop listening and free the mic (before the buddy speaks, or when the session ends). */
    release() { wanted = false; resetTurn(); close(); warnedSilent = false; },
    /** Milliseconds since the mic was freed (Bluetooth takes a moment to switch back). */
    get closedAgo() { return closedAt ? performance.now() - closedAt : Infinity; },
    get listening() { return wanted; },
    get hearing() { return wanted && speaking; },
  };
})();

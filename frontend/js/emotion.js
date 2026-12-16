/**
 * EmotionEcho — Emotion Service
 * Runs the camera and, every few seconds, reads your mood on this device (mood-model.js),
 * then sends only the result to the server (POST /emotion/reading), which tracks how your
 * mood moves over the session.
 *
 * The tone of your voice comes from what you say in call mode (addVoiceTurn): the next
 * face reading after a spoken turn blends it in. The mic is never held for mood sensing,
 * because on phones an open mic switches Bluetooth into phone-call mode and silences the
 * buddy's voice. In chat mode you're typing, so there's no voice to read.
 */

const emotionService = (() => {
  /* ── State ──────────────────────────────────────────────────── */
  let stream         = null;   // camera MediaStream (video only)
  let intervalHandle = null;
  let intervalMs     = CONFIG.DEFAULT_INTERVAL_MS;
  let useAudio       = false;  // use the tone of your voice from call turns
  let faceEnabled    = true;
  let isRunning      = false;
  let voiceTurn      = null;   // { probs, at }: tone of your last spoken turn, not yet used
  const VOICE_FRESH_MS = 20000;

  /* ── DOM refs ───────────────────────────────────────────────── */
  const video   = document.getElementById('videoEl');

  /* ── Callbacks (set by app.js) ──────────────────────────────── */
  let onResult  = () => {};
  let onError   = () => {};
  let failStreak = 0;          // consecutive failed scans; app.js is told at 3, and again on recovery

  /* ── Camera ─────────────────────────────────────────────────── */
  async function requestCamera() {
    // The camera picked in setup or the profile, else a physical one (not OBS/Iriun/etc.).
    stream = await Devices.open({ video: true, audio: false });
    video.srcObject = stream;
    await video.play();
    return stream;
  }

  function stopCamera() {
    if (stream) {
      stream.getTracks().forEach(t => t.stop());
      stream = null;
    }
    video.srcObject = null;
  }

  function loadModels() {
    return moodModel.load(p => { if (typeof window.onModelProgress === 'function') window.onModelProgress(p); });
  }

  /* ── One detection cycle ────────────────────────────────────── */
  let inFlight = false;
  let runId = 0;   // bumps on stop, so a late response from an old run is ignored

  async function detect() {
    if (!stream || !isRunning || inFlight) return;
    // Tab in the background: skip. Saves your battery, and you're not looking anyway.
    if (document.hidden) return;
    if (!faceEnabled) return;   // face is the required signal; pause when off

    // The mood models run on this device; they download once, on the first session.
    if (!moodModel.ready) {
      loadModels()
        .then(() => { if (isRunning) detect(); })   // first reading as soon as they're ready
        .catch(err => { console.warn('Mood models failed to load:', err.message); onError("Mood reading couldn't start: " + err.message); });
      return;
    }

    inFlight = true;
    const myRun = runId;
    try {
      // The tone of your last spoken turn, if recent, is blended into this reading once.
      const tone = useAudio && voiceTurn && performance.now() - voiceTurn.at < VOICE_FRESH_MS ? voiceTurn.probs : null;
      const r = await moodModel.read(video, null, tone);
      if (!isRunning || myRun !== runId) return;
      if (tone && !r.no_face) voiceTurn = null;

      // Only the result goes to the server, which keeps the session's smoothed mood.
      const data = await session.sync(state => apiFetch(CONFIG.ENDPOINTS.emotionReading, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: session.id, state,
          no_face: !!r.no_face,
          emotion: r.emotion || null,
          confidence: r.confidence || 0,
          face_emotion: r.face_emotion || null,
          audio_emotion: r.audio_emotion || null,
          mode: r.mode || null,
          latency_ms: r.latency_ms || 0,
        }),
      }, 15000));
      if (!isRunning || myRun !== runId) return;   // session ended while this scan was in flight
      if (failStreak >= 3 && typeof window.onSensingRecovered === 'function') window.onSensingRecovered();
      failStreak = 0;

      // Nobody in view — not a reading; tell the UI but don't invent an emotion.
      if (data.no_face) {
        if (typeof window.onNoFace === 'function') window.onNoFace(data.latency_ms, !!r.too_dark);
        return;
      }

      const emotion    = data.emotion    ?? 'neutral';
      const confidence = data.confidence ?? 0;
      const latencyMs  = data.latency_ms ?? r.latency_ms ?? 0;

      onResult({
        emotion,
        confidence,
        latencyMs,
        mode:          data.mode          ?? null,
        faceEmotion:   data.face_emotion  ?? null,
        audioEmotion:  data.audio_emotion ?? null,
      });

      if (typeof window.onEmotionUpdate === 'function') {
        window.onEmotionUpdate(emotion, confidence, latencyMs);
      }

      // Sensors show recovery after a low point (fires once per session)
      if (data.feeling_better && typeof window.onFeelingBetter === 'function') {
        window.onFeelingBetter('sensors');
      }

    } catch (err) {
      if (!isRunning || myRun !== runId) return;
      failStreak++;
      console.warn('Mood scan failed:', err.message);
      if (failStreak === 3) onError(friendlyError(err));
    } finally {
      inFlight = false;
    }
  }

  /* ── Public API ─────────────────────────────────────────────── */
  return {
    get isRunning() { return isRunning; },

    /** Use the tone of your voice (from call turns) in mood readings. */
    setAudio(enabled) { useAudio = !!enabled; if (!useAudio) voiceTurn = null; },
    async setAudioEnabled(enabled) { this.setAudio(enabled); return useAudio; },

    /** Acquire the camera. Call before startTracking(). */
    async startCamera() {
      await requestCamera();
      return { audio: useAudio };
    },

    /** Begin the periodic detection loop (and the one-time model download). */
    startTracking() {
      if (isRunning) return;
      isRunning = true;
      failStreak = 0;
      voiceTurn = null;
      detect();
      intervalHandle = setInterval(detect, intervalMs);
    },

    /** Stop the detection loop (leaves camera untouched). */
    stopTracking() {
      isRunning = false;
      runId++;
      voiceTurn = null;
      clearInterval(intervalHandle);
      intervalHandle = null;
    },

    /** Release the camera. */
    stopCamera() { stopCamera(); },

    /** Toggle face sensing (the required signal — off pauses detection). */
    setFaceEnabled(enabled) { faceEnabled = enabled; },

    /** A spoken call turn (16 kHz samples): read its tone for the next face reading. */
    async addVoiceTurn(samples) {
      if (!useAudio || !isRunning || !moodModel.ready || !samples) return;
      try {
        const probs = await moodModel.readVoice(samples);
        if (probs) voiceTurn = { probs, at: performance.now() };
        if (isRunning && !inFlight) detect();   // fold it into a reading right away
      } catch (err) { console.warn('Voice tone read failed:', err.message); }
    },

    setInterval(ms)   { intervalMs = ms; },
    onResult(fn)      { onResult = fn; },
    onError(fn)       { onError = fn; },
  };
})();

/**
 * EmotionEcho — Emotion Service
 * Manages camera stream, optional audio capture, and periodic
 * calls to POST /emotion/realtime.
 */

const emotionService = (() => {
  /* ── State ──────────────────────────────────────────────────── */
  let stream         = null;   // MediaStream (camera + mic)
  let intervalHandle = null;   // setInterval handle
  let intervalMs     = CONFIG.DEFAULT_INTERVAL_MS;
  let useAudio       = false;
  let faceEnabled    = true;
  let isRunning      = false;
  let mediaRecorder  = null;
  let audioChunks    = [];
  /** One context for mic tap — created after user starts session (gesture), so resume works on later ticks */
  let sharedAudioCtx = null;

  async function getMicAudioContext() {
    if (!sharedAudioCtx || sharedAudioCtx.state === 'closed') {
      sharedAudioCtx = new AudioContext();
    }
    await sharedAudioCtx.resume().catch(() => {});
    return sharedAudioCtx;
  }

  function closeMicAudioContext() {
    if (sharedAudioCtx && sharedAudioCtx.state !== 'closed') {
      sharedAudioCtx.close().catch(() => {});
    }
    sharedAudioCtx = null;
  }

  function pickRecorderMimeType() {
    const candidates = [
      'audio/webm;codecs=opus',
      'audio/webm',
      'audio/ogg;codecs=opus',
    ];
    for (const t of candidates) {
      if (MediaRecorder.isTypeSupported(t)) return t;
    }
    return '';
  }

  function writeAscii(view, offset, s) {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  }

  /** Float32 mono → 16-bit PCM WAV Blob at sampleRate Hz (backend / librosa friendly). */
  function encodeWavPCM16(samples, sampleRate) {
    const numChannels = 1;
    const bitsPerSample = 16;
    const blockAlign = (numChannels * bitsPerSample) / 8;
    const byteRate = sampleRate * blockAlign;
    const dataSize = samples.length * 2;
    const buffer = new ArrayBuffer(44 + dataSize);
    const view = new DataView(buffer);
    writeAscii(view, 0, 'RIFF');
    view.setUint32(4, 36 + dataSize, true);
    writeAscii(view, 8, 'WAVE');
    writeAscii(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, numChannels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, byteRate, true);
    view.setUint16(32, blockAlign, true);
    view.setUint16(34, bitsPerSample, true);
    writeAscii(view, 36, 'data');
    view.setUint32(40, dataSize, true);
    let off = 44;
    for (let i = 0; i < samples.length; i++, off += 2) {
      const x = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(off, x < 0 ? x * 0x8000 : x * 0x7fff, true);
    }
    return new Blob([buffer], { type: 'audio/wav' });
  }

  /** Decode recorded blob and emit 16 kHz mono WAV for predict_audio / fusion. */
  async function blobToWav16kMono(blob) {
    const ab = await blob.arrayBuffer();
    const ctx = new AudioContext();
    try {
      await ctx.resume();
      const audioBuffer = await ctx.decodeAudioData(ab.slice(0));
      const ch = audioBuffer.numberOfChannels;
      const len = audioBuffer.length;
      const sr = audioBuffer.sampleRate;
      const mono = new Float32Array(len);
      for (let c = 0; c < ch; c++) {
        const data = audioBuffer.getChannelData(c);
        for (let i = 0; i < len; i++) mono[i] += data[i] / ch;
      }
      const targetSr = 16000;
      const newLen = Math.max(1, Math.round((len * targetSr) / sr));
      const out = new Float32Array(newLen);
      for (let i = 0; i < newLen; i++) {
        const srcPos = (i * sr) / targetSr;
        const i0 = Math.floor(srcPos);
        const i1 = Math.min(i0 + 1, len - 1);
        const t = srcPos - i0;
        out[i] = mono[i0] * (1 - t) + mono[i1] * t;
      }
      return encodeWavPCM16(out, targetSr);
    } finally {
      await ctx.close();
    }
  }

  /* ── DOM refs ───────────────────────────────────────────────── */
  const video   = document.getElementById('videoEl');
  // Capture canvas is off-DOM (the Day-5 layout no longer ships a <canvas>).
  const canvas  = document.createElement('canvas');
  const ctx     = canvas.getContext('2d');

  /* ── Callbacks (set by app.js) ──────────────────────────────── */
  let onResult  = () => {};
  let onError   = () => {};
  let failStreak = 0;          // consecutive failed scans; app.js is told at 3, and again on recovery

  /* ── Camera ─────────────────────────────────────────────────── */
  async function requestCamera() {
    const constraints = {
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: useAudio,
    };
    stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = stream;
    await video.play();
    return stream;
  }

  function stopCamera() {
    closeMicAudioContext();
    if (stream) {
      stream.getTracks().forEach(t => t.stop());
      stream = null;
    }
    video.srcObject = null;
  }

  /**
   * Re-request camera/mic with current useAudio flag. Call after turning audio on mid-session
   * so the stream actually includes a microphone track.
   */
  async function reconnectStream() {
    if (!isRunning) return;
    stopCamera();
    await requestCamera();
  }

  /* ── Capture frame as JPEG blob ─────────────────────────────── */
  function captureFrame() {
    if (!video.videoWidth) return Promise.resolve(null);   // stream not producing frames yet
    canvas.width  = video.videoWidth;
    canvas.height = video.videoHeight;
    // The <video> is only mirrored with CSS for display; its frames are the true
    // camera image, so draw them as-is (no flip).
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    return new Promise(resolve =>
      canvas.toBlob(resolve, 'image/jpeg', 0.85)
    );
  }

  /* ── Audio: prefer raw PCM → WAV (reliable for librosa); WebM decode as fallback ─ */
  function recordAudioClipWebmFallback(durationMs, resolve) {
    const audioTrack = stream.getAudioTracks()[0];
    if (!audioTrack || audioTrack.readyState === 'ended') return resolve(null);

    const audioStream = new MediaStream([audioTrack]);
    audioChunks = [];

    const mimeType = pickRecorderMimeType();
    const options = mimeType ? { mimeType } : {};

    try {
      mediaRecorder = new MediaRecorder(audioStream, options);
      mediaRecorder.ondataavailable = e => {
        if (e.data.size > 0) audioChunks.push(e.data);
      };
      mediaRecorder.onstop = () => {
        const rawType = (mimeType && mimeType.split(';')[0]) || 'audio/webm';
        const wrapped = new Blob(audioChunks, { type: rawType });
        if (wrapped.size < 512) {
          resolve(null);
          return;
        }
        blobToWav16kMono(wrapped)
          .then(wav => resolve(wav))
          .catch(() => resolve(wrapped));
      };
      mediaRecorder.onerror = () => resolve(null);
      mediaRecorder.start(Math.min(250, durationMs));
      setTimeout(() => {
        if (mediaRecorder && mediaRecorder.state !== 'inactive') {
          mediaRecorder.stop();
        }
      }, durationMs);
    } catch (_) {
      resolve(null);
    }
  }

  function recordAudioClip(durationMs = 3000) {
    return new Promise((resolve) => {
      if (!stream || !useAudio) return resolve(null);

      const audioTrack = stream.getAudioTracks()[0];
      if (!audioTrack || audioTrack.readyState === 'ended') return resolve(null);

      const audioStream = new MediaStream([audioTrack]);

      (async () => {
        let ctx;
        try {
          ctx = await getMicAudioContext();
        } catch (_) {
          recordAudioClipWebmFallback(durationMs, resolve);
          return;
        }

        let scriptNode;
        try {
          scriptNode = ctx.createScriptProcessor(4096, 1, 1);
        } catch (_) {
          recordAudioClipWebmFallback(durationMs, resolve);
          return;
        }

        const chunks = [];
        const source = ctx.createMediaStreamSource(audioStream);
        scriptNode.onaudioprocess = (ev) => {
          const input = ev.inputBuffer.getChannelData(0);
          chunks.push(new Float32Array(input));
        };
        const mute = ctx.createGain();
        mute.gain.value = 0;
        source.connect(scriptNode);
        scriptNode.connect(mute);
        mute.connect(ctx.destination);

        setTimeout(async () => {
          try {
            scriptNode.disconnect();
            source.disconnect();
            mute.disconnect();
          } catch (_) { /* noop */ }

          const sampleRate = ctx.sampleRate;

          let total = 0;
          for (const c of chunks) total += c.length;
          if (total < sampleRate * 0.25) {
            resolve(null);
            return;
          }

          const merged = new Float32Array(total);
          let off = 0;
          for (const c of chunks) {
            merged.set(c, off);
            off += c.length;
          }

          const targetSr = 16000;
          const newLen = Math.max(1, Math.round((merged.length * targetSr) / sampleRate));
          const out = new Float32Array(newLen);
          for (let i = 0; i < newLen; i++) {
            const srcPos = (i * sampleRate) / targetSr;
            const i0 = Math.floor(srcPos);
            const i1 = Math.min(i0 + 1, merged.length - 1);
            const t = srcPos - i0;
            out[i] = merged[i0] * (1 - t) + merged[i1] * t;
          }
          resolve(encodeWavPCM16(out, targetSr));
        }, durationMs);
      })();
    });
  }

  /* ── One detection cycle ────────────────────────────────────── */
  let inFlight = false;
  let runId = 0;   // bumps on stop, so a late response from an old run is ignored

  async function detect() {
    if (!stream || !isRunning || inFlight) return;
    // Tab in the background: skip. Saves your CPU and the server, and you're not looking anyway.
    if (document.hidden) return;
    if (!faceEnabled) return;   // face is the required signal; pause when off

    inFlight = true;
    const myRun = runId;
    try {
      const [frameBlob, audioBlob] = await Promise.all([
        captureFrame(),
        recordAudioClip(2500),
      ]);

      if (!frameBlob) return;

      const form = new FormData();
      form.append('session_id', session.id);
      form.append('face_image', frameBlob, 'frame.jpg');
      if (audioBlob && audioBlob.size > 0) {
        const name = audioBlob.type.includes('wav') ? 'audio.wav' : 'audio.bin';
        form.append('audio_file', audioBlob, name);
      }

      const t0 = performance.now();
      const data = await apiFetch(CONFIG.ENDPOINTS.emotionRealtime, { method: 'POST', body: form }, 15000);
      if (!isRunning || myRun !== runId) return;   // session ended while this scan was in flight
      if (failStreak >= 3 && typeof window.onSensingRecovered === 'function') window.onSensingRecovered();
      failStreak = 0;

      // Nobody in view — not a reading; tell the UI but don't invent an emotion.
      if (data.no_face) {
        if (typeof window.onNoFace === 'function') window.onNoFace(data.latency_ms);
        return;
      }

      const emotion    = data.emotion    ?? 'neutral';
      const confidence = data.confidence ?? 0;
      const latencyMs  = data.latency_ms ?? Math.round(performance.now() - t0);

      onResult({
        emotion,
        confidence,
        latencyMs,
        mode:          data.mode          ?? null,
        faceEmotion:   data.face_emotion  ?? null,
        audioEmotion:  data.audio_emotion ?? null,
      });

      // Day-5 layout hook (app.js updates pill, avatar, trail, latency)
      if (typeof window.onEmotionUpdate === 'function') {
        window.onEmotionUpdate(emotion, confidence, latencyMs);
      }

      // Day 10 — sensors show recovery after a low point (fires once per session)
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

    setAudio(enabled) { useAudio = enabled; },

    /* ── Day-5 layout API (app.js) ──────────────────────────────── */

    /** Acquire camera (+ mic if audio on). Call before startTracking(). */
    async startCamera() {
      try {
        await requestCamera();
      } catch (err) {
        // Camera + mic are requested together; a denied/missing mic would
        // otherwise take the camera down with it. Retry with video only.
        if (!useAudio) throw err;
        useAudio = false;
        await requestCamera();   // still throws if the camera itself is unavailable
      }
      if (useAudio) await getMicAudioContext();
      return { audio: useAudio };
    },

    /** Begin the periodic detection loop. */
    startTracking() {
      if (isRunning) return;
      isRunning = true;
      failStreak = 0;
      detect();
      intervalHandle = setInterval(detect, intervalMs);
    },

    /** Stop the detection loop (leaves camera untouched). */
    stopTracking() {
      isRunning = false;
      runId++;
      clearInterval(intervalHandle);
      intervalHandle = null;
    },

    /** Release camera + mic. */
    stopCamera() { stopCamera(); },

    /** Toggle face sensing (the required signal — off pauses detection). */
    setFaceEnabled(enabled) { faceEnabled = enabled; },

    /** Toggle audio sensing; re-acquires the stream mid-session. */
    async setAudioEnabled(enabled) {
      useAudio = enabled;
      if (!isRunning) return useAudio;
      try {
        await reconnectStream();
        if (useAudio) await getMicAudioContext();
      } catch (_) {
        // Mic denied — get the camera back without it rather than losing both.
        useAudio = false;
        try { await requestCamera(); } catch (_) { /* camera gone too */ }
      }
      return useAudio;
    },

    /** Re-acquire getUserMedia (e.g. after enabling mic mid-session). */
    reconnectStream,
    setInterval(ms)   { intervalMs = ms; },
    onResult(fn)      { onResult = fn; },
    onError(fn)       { onError = fn; },

    async start() {
      if (isRunning) return;
      await requestCamera();
      if (useAudio) {
        await getMicAudioContext();
      }
      isRunning = true;
      // First detection immediately, then periodic
      detect();
      intervalHandle = setInterval(detect, intervalMs);
    },

    stop() {
      isRunning = false;
      runId++;
      clearInterval(intervalHandle);
      intervalHandle = null;
      stopCamera();
    },

    updateInterval(ms) {
      intervalMs = ms;
      if (isRunning) {
        clearInterval(intervalHandle);
        intervalHandle = setInterval(detect, intervalMs);
      }
    },
  };
})();

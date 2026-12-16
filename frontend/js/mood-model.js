/**
 * EmotionEcho — mood models in the browser.
 *
 * Runs the face (ViT, FER2013) and voice (CNN, RAVDESS) models on the user's own device
 * with onnxruntime-web, so camera frames and mic clips never leave it. Only the result
 * (a label and a confidence) is sent to the server, which tracks the session's mood.
 *
 * Every step mirrors the Python pipeline the models were trained and validated with
 * (ml/preprocessing/*.py, ml/predict_fusion.py), so a reading here matches a server one:
 *   face:  Haar cascade (two passes, largest face) → 8% padding → centered square →
 *          grayscale → PIL-style bilinear resize to 224 → ImageNet normalize
 *   voice: 16 kHz, first 3 s → DC removed → silence gate (RMS < 0.006) → zero-pad to 3 s → peak-normalize
 *   fusion: 0.85 face + 0.15 voice; no face in view = no reading.
 * The ONNX graphs (ml/export_onnx.py) already output the shared 7 labels' probabilities.
 *
 * Model files are cached by the browser after the first visit (Cache Storage).
 */
const moodModel = (() => {
  const LABELS = ['angry', 'disgust', 'fearful', 'happy', 'neutral', 'sad', 'surprised'];
  const FACE_WEIGHT = 0.85, AUDIO_WEIGHT = 0.15;
  const SILENCE_RMS = 0.006, SR = 16000, CLIP = 3 * SR, SIZE = 224;
  const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

  const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/ort.wasm.min.js';
  const ORT_WASM = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/';
  const CV_URL = 'https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.10.0-release.1/dist/opencv.js';
  const CACHE = 'ee-models-v1';

  let faceSess = null, audioSess = null, cascade = null;
  let loading = null, ready = false;
  const canvas = document.createElement('canvas');
  const ctx2d = canvas.getContext('2d', { willReadFrequently: true });

  /* ── Loading ─────────────────────────────────────────────────── */

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = src; s.async = true; s.crossOrigin = 'anonymous';
      s.onload = resolve;
      s.onerror = () => reject(new Error('Could not load ' + src.split('/').pop()));
      document.head.appendChild(s);
    });
  }

  /** Fetch a file once, then serve it from the browser cache. Reports bytes loaded. */
  async function fetchCached(url, onBytes) {
    let cache = null;
    try { cache = await caches.open(CACHE); } catch { /* private mode: no cache */ }
    const hit = cache && await cache.match(url);
    if (hit) { const b = await hit.arrayBuffer(); onBytes(b.byteLength, b.byteLength); return b; }

    // Phones drop connections; retry a failed download a couple of times before giving up.
    let parts, got;
    for (let attempt = 1; ; attempt++) {
      try {
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`Model download failed (${resp.status})`);
        const total = Number(resp.headers.get('content-length')) || 0;
        const reader = resp.body.getReader();
        parts = []; got = 0;
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          parts.push(value); got += value.length;
          onBytes(got, total);
        }
        break;
      } catch (err) {
        if (attempt >= 3) throw new Error(`Couldn't download the mood models (${err.message}). Check your connection.`);
        onBytes(0, 0);
        await new Promise(r => setTimeout(r, 1500 * attempt));
      }
    }
    const buf = new Uint8Array(got);
    let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
    if (cache) cache.put(url, new Response(buf, { headers: { 'content-type': 'application/octet-stream' } })).catch(() => {});
    return buf.buffer;
  }

  async function opencvReady() {
    // @techstark/opencv-js exposes `cv` either as a promise or as a module still initializing.
    if (typeof cv === 'undefined') throw new Error('OpenCV did not load');
    if (cv instanceof Promise) { window.cv = await cv; return; }
    if (cv.Mat) return;
    await new Promise(r => { cv.onRuntimeInitialized = r; });
  }

  /**
   * Download and start both models (once). onProgress(fraction 0..1) is called as files arrive.
   * Safe to call repeatedly; later calls share the first load.
   */
  function load(onProgress = () => {}) {
    if (loading) return loading;
    loading = (async () => {
      const base = CONFIG.MODEL_BASE;
      const files = { face: base + 'face.f16w.onnx', audio: base + 'audio.onnx', haar: 'models/haarcascade_frontalface_default.xml' };
      const sizes = { face: 172e6, audio: 11.3e6, haar: 0.93e6, libs: 22e6 };
      const done = { face: 0, audio: 0, haar: 0, libs: 0 };
      const total = Object.values(sizes).reduce((a, b) => a + b, 0);
      const tick = (k) => (got, all) => { if (all) sizes[k] = all; done[k] = got; onProgress(Math.min(1, Object.values(done).reduce((a, b) => a + b, 0) / total)); };

      const libs = Promise.all([loadScript(ORT_URL), loadScript(CV_URL)]).then(async () => {
        await opencvReady();
        tick('libs')(sizes.libs, sizes.libs);
      });
      const [faceBuf, audioBuf, haarBuf] = await Promise.all([
        fetchCached(files.face, tick('face')),
        fetchCached(files.audio, tick('audio')),
        fetchCached(files.haar, tick('haar')),
        libs,
      ]);

      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.logLevel = 'error';   // its harmless 'Unknown CPU vendor' warning shows up as a console error
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all', logSeverityLevel: 3 };
      [faceSess, audioSess] = await Promise.all([
        ort.InferenceSession.create(faceBuf, opts),
        ort.InferenceSession.create(audioBuf, opts),
      ]);

      cv.FS_createDataFile('/', 'haar.xml', new Uint8Array(haarBuf), true, false, false);
      cascade = new cv.CascadeClassifier();
      if (!cascade.load('haar.xml')) throw new Error('Face detector did not load');

      // Warm up both models so the first real reading isn't slow.
      await faceSess.run({ pixels: new ort.Tensor('float32', new Float32Array(3 * SIZE * SIZE), [1, 3, SIZE, SIZE]) });
      await audioSess.run({ wave: new ort.Tensor('float32', new Float32Array(CLIP), [1, CLIP]) });
      ready = true;
      onProgress(1);
    })();
    loading.catch(() => { loading = null; });   // a failed load can be retried
    return loading;
  }

  /* ── Face ────────────────────────────────────────────────────── */

  /** Largest face, Haar two-pass exactly as FacePreprocessor.detect_face. */
  function detectFaceIn(gray) {
    const faces = new cv.RectVector();
    try {
      cascade.detectMultiScale(gray, faces, 1.1, 5, 0, new cv.Size(60, 60), new cv.Size(0, 0));
      if (faces.size() === 0) cascade.detectMultiScale(gray, faces, 1.05, 3, 0, new cv.Size(48, 48), new cv.Size(0, 0));
      let best = null;
      for (let i = 0; i < faces.size(); i++) {
        const f = faces.get(i);
        if (!best || f.width * f.height > best.width * best.height) best = { x: f.x, y: f.y, width: f.width, height: f.height };
      }
      return best;
    } finally { faces.delete(); }
  }

  /**
   * Remembers how bright the frame was, so "no face" in a very dark room can say
   * "too dark" instead. (Re-detecting on a contrast-equalized copy was tried and
   * dropped: it found faces only erratically and turned near-black noise into readings.)
   */
  let lastBrightness = 255;
  const TOO_DARK = 15;   // mean gray level (0-255); faces were still found at ~9 in tests
  function detectFace(gray) {
    lastBrightness = cv.mean(gray)[0];
    return detectFaceIn(gray);
  }

  /**
   * PIL Image.resize(BILINEAR) for one 8-bit channel, including its antialiasing when
   * shrinking and its fixed-point rounding (Pillow's Resample.c), so the model sees the
   * same pixels torchvision's Resize produced in training and on the server.
   */
  const PREC = 22;
  function pilCoeffs(inSize, outSize) {
    const scale = inSize / outSize, fscale = Math.max(scale, 1), support = fscale;
    const ksize = Math.ceil(support) * 2 + 1;
    const bounds = new Int32Array(outSize * 2), k = new Int32Array(outSize * ksize);
    const tmp = new Float64Array(ksize);
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale, ss = 1 / fscale;
      let xmin = Math.trunc(center - support + 0.5); if (xmin < 0) xmin = 0;
      let xmax = Math.trunc(center + support + 0.5); if (xmax > inSize) xmax = inSize;
      xmax -= xmin;
      let ww = 0;
      for (let x = 0; x < xmax; x++) {
        let t = (x + xmin - center + 0.5) * ss; t = t < 0 ? -t : t;
        const w = t < 1 ? 1 - t : 0;
        tmp[x] = w; ww += w;
      }
      for (let x = 0; x < xmax; x++) {
        const w = ww ? tmp[x] / ww : 0;
        k[xx * ksize + x] = w < 0 ? Math.trunc(-0.5 + w * (1 << PREC)) : Math.trunc(0.5 + w * (1 << PREC));
      }
      bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
    }
    return { bounds, k, ksize };
  }
  const clip8 = (v) => { v = Math.floor(v / (1 << PREC)); return v < 0 ? 0 : v > 255 ? 255 : v; };
  function pilResize(src, w, h, ow, oh) {
    let cur = src, cw = w;
    if (ow !== w) {   // horizontal pass
      const { bounds, k, ksize } = pilCoeffs(w, ow);
      const out = new Uint8Array(ow * h);
      for (let y = 0; y < h; y++) for (let xx = 0; xx < ow; xx++) {
        const xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1];
        let ss = 1 << (PREC - 1);
        for (let x = 0; x < xmax; x++) ss += cur[y * cw + x + xmin] * k[xx * ksize + x];
        out[y * ow + xx] = clip8(ss);
      }
      cur = out; cw = ow;
    }
    if (oh !== h) {   // vertical pass
      const { bounds, k, ksize } = pilCoeffs(h, oh);
      const out = new Uint8Array(cw * oh);
      for (let yy = 0; yy < oh; yy++) {
        const ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1];
        for (let x = 0; x < cw; x++) {
          let ss = 1 << (PREC - 1);
          for (let y = 0; y < ymax; y++) ss += cur[(y + ymin) * cw + x] * k[yy * ksize + y];
          out[yy * cw + x] = clip8(ss);
        }
      }
      cur = out;
    }
    return cur;
  }

  /** Grayscale face region → model input (1,3,224,224): gray copied to 3 channels, normalized. */
  function toPixels(gray8, side) {
    const px = side === SIZE ? gray8 : pilResize(gray8, side, side, SIZE, SIZE);
    const n = SIZE * SIZE, data = new Float32Array(3 * n);
    for (let c = 0; c < 3; c++) {
      const m = MEAN[c], s = STD[c], o = c * n;
      for (let i = 0; i < n; i++) data[o + i] = (px[i] / 255 - m) / s;
    }
    return new ort.Tensor('float32', data, [1, 3, SIZE, SIZE]);
  }

  /** Face probabilities for the current frame, or null when nobody is in view. */
  async function readFace(source) {
    const w = source.videoWidth || source.naturalWidth || source.width;
    const h = source.videoHeight || source.naturalHeight || source.height;
    if (!w || !h) return null;
    canvas.width = w; canvas.height = h;
    ctx2d.drawImage(source, 0, 0, w, h);
    const rgba = cv.matFromImageData(ctx2d.getImageData(0, 0, w, h));
    const gray = new cv.Mat();
    try {
      cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
      const f = detectFace(gray);
      if (!f) return null;
      // 8% padding, clipped to the frame; then the centered square of that region.
      const pad = Math.trunc(0.08 * Math.max(f.width, f.height));
      const x1 = Math.max(0, f.x - pad), y1 = Math.max(0, f.y - pad);
      const x2 = Math.min(w, f.x + f.width + pad), y2 = Math.min(h, f.y + f.height + pad);
      const rw = x2 - x1, rh = y2 - y1, side = Math.min(rw, rh);
      const sx = x1 + Math.trunc((rw - side) / 2), sy = y1 + Math.trunc((rh - side) / 2);
      const crop = new Uint8Array(side * side);
      for (let y = 0; y < side; y++) crop.set(gray.data.subarray((sy + y) * w + sx, (sy + y) * w + sx + side), y * side);
      const out = await faceSess.run({ pixels: toPixels(crop, side) });
      return Array.from(out.probs.data);
    } finally { rgba.delete(); gray.delete(); }
  }

  /* ── Voice ───────────────────────────────────────────────────── */

  /** 16 kHz mono samples → voice probabilities, or null for a silent / no-speech clip. */
  async function readVoice(samples) {
    if (!samples || samples.length < SR * 0.25) return null;
    // The server reads at most the first 3 s (librosa.load(duration=3.0)).
    if (samples.length > CLIP) samples = samples.subarray(0, CLIP);
    // Same values the server saw: 16-bit PCM WAV, read back as int16 / 32768.
    const x = new Float32Array(samples.length);
    let mean = 0;
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      x[i] = Math.trunc(s < 0 ? s * 0x8000 : s * 0x7fff) / 32768;
      mean += x[i];
    }
    mean /= x.length;
    let sq = 0;
    for (let i = 0; i < x.length; i++) { x[i] -= mean; sq += x[i] * x[i]; }
    if (Math.sqrt(sq / x.length) < SILENCE_RMS) return null;
    // Pad with zeros at the end to exactly 3 s.
    const wave = new Float32Array(CLIP);
    wave.set(x);
    let peak = 0;
    for (let i = 0; i < CLIP; i++) peak = Math.max(peak, Math.abs(wave[i]));
    for (let i = 0; i < CLIP; i++) wave[i] /= (peak + 1e-8);
    const out = await audioSess.run({ wave: new ort.Tensor('float32', wave, [1, CLIP]) });
    return Array.from(out.probs.data);
  }

  /* ── Fusion ──────────────────────────────────────────────────── */

  const argmax = (p) => p.reduce((b, v, i) => (v > p[b] ? i : b), 0);

  /**
   * One mood reading from a video frame and an optional voice clip (16 kHz samples) or an
   * already-read voice tone (voiceProbs, e.g. from the user's last spoken call turn).
   * Returns { no_face: true } or { emotion, confidence, mode, face_emotion, audio_emotion, latency_ms }.
   */
  async function read(video, samples, voiceProbs = null) {
    if (!ready) throw new Error('Mood models are still loading');
    const t0 = performance.now();
    const [face, voice] = await Promise.all([readFace(video), voiceProbs || (samples ? readVoice(samples) : null)]);
    if (!face) return { no_face: true, too_dark: lastBrightness < TOO_DARK, latency_ms: Math.round(performance.now() - t0) };
    const probs = voice ? face.map((f, i) => FACE_WEIGHT * f + AUDIO_WEIGHT * voice[i]) : face;
    const top = argmax(probs);
    return {
      emotion: LABELS[top],
      confidence: probs[top],
      mode: voice ? 'fusion' : 'face_only',
      face_emotion: LABELS[argmax(face)],
      audio_emotion: voice ? LABELS[argmax(voice)] : null,
      latency_ms: Math.round(performance.now() - t0),
      probabilities: Object.fromEntries(LABELS.map((l, i) => [l, probs[i]])),
    };
  }

  return {
    LABELS,
    load,
    read,
    readFace, readVoice,   // exposed for the accuracy check against the server models
    get ready() { return ready; },
    get loading() { return !!loading && !ready; },
  };
})();

/**
 * EmotionEcho — Configuration
 * Centralised constants for the entire frontend.
 */

const CONFIG_IS_LOCAL = /^(localhost|127\.0\.0\.1|\[::1\]|)$/.test(location.hostname);

const CONFIG = {
  /** Backend base URL. On this machine (localhost) it's the local FastAPI server; on the
   *  live site the API is served from the same address under /api (Vercel functions).
   *  Override for testing: localStorage.setItem('ee_api_base', 'http://localhost:8010') */
  API_BASE: (() => {
    let override = null;
    try { override = localStorage.getItem('ee_api_base'); } catch {}
    return override || (CONFIG_IS_LOCAL ? 'http://localhost:8000' : '/api');
  })(),

  /** Where the browser downloads the mood models (ml/export_onnx.py) from: a local copy in
   *  frontend/models/ during development, the public Hugging Face model repo when live. */
  MODEL_BASE: (() => {
    let override = null;
    try { override = localStorage.getItem('ee_model_base'); } catch {}
    return override || (CONFIG_IS_LOCAL ? 'models/'
      : 'https://huggingface.co/sa-wasay/emotion-echo-models/resolve/main/');
  })(),

  /** Endpoints */
  ENDPOINTS: {
    health:         '/health',
    emotionDetect:  '/emotion/detect',
    emotionRealtime:'/emotion/realtime',
    emotionReading: '/emotion/reading',
    chatMessage:    '/chat/message',
    chatWrapup:     '/chat/wrapup',
    chatVoice:      '/chat/voice',
    chatSpeak:      '/chat/speak',
  },

  /** Default detection interval (ms) */
  DEFAULT_INTERVAL_MS: 10_000,

  /** Max emotion history pills to show */
  HISTORY_MAX: 12,

  /** Emotions recognised by the fusion model */
  EMOTIONS: ['angry', 'disgust', 'fearful', 'happy', 'neutral', 'sad', 'surprised'],



  /** Colour class per emotion (css/theme.css) */
  FILL_CLASS: {
    happy:    'fill-happy',
    sad:      'fill-sad',
    angry:    'fill-angry',
    fearful:  'fill-fearful',
    disgust:  'fill-disgust',
    surprised:'fill-surprised',
    neutral:  'fill-neutral',
  },
};

Object.freeze(CONFIG);

/**
 * fetch() for the API with a timeout and errors that say what happened.
 * Throws an Error with .kind = 'timeout' | 'offline' | 'http' (and .status for http).
 */
async function apiFetch(path, options = {}, timeoutMs = 20000) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  let resp;
  try {
    resp = await fetch(CONFIG.API_BASE + path, { ...options, signal: ctl.signal });
  } catch (e) {
    const err = new Error(e.name === 'AbortError' ? 'timeout' : 'offline');
    err.kind = err.message;
    throw err;
  } finally {
    clearTimeout(timer);
  }
  if (!resp.ok) {
    const body = await resp.json().catch(() => ({}));
    const err = new Error(typeof body.detail === 'string' ? body.detail : (resp.statusText || 'Request failed'));
    err.kind = 'http';
    err.status = resp.status;
    err.retryAfter = resp.headers.get('Retry-After');
    throw err;
  }
  return resp.json();
}

/** A short, human sentence for an apiFetch error. */
function friendlyError(err) {
  if (!navigator.onLine) return "You're offline. Check your connection.";
  switch (err && err.kind) {
    case 'timeout': return 'The server took too long to answer (it may be waking up; try again in a moment).';
    case 'offline': return "Can't reach EmotionEcho right now. Check your internet connection and try again.";
    case 'http':
      if (err.status === 429) return err.retryAfter
        ? `Gemini's rate limit was hit. Try again in about ${err.retryAfter}s.`
        : "Gemini's rate limit was hit. Give it a minute.";
      if (err.status === 422) return "That message couldn't be sent (it may be too long).";
      return err.message;
    default: return (err && err.message) || 'Something went wrong.';
  }
}

/**
 * Camera / mic choice. Browsers list devices in arbitrary order, and many laptops have
 * virtual cameras (OBS, Iriun, DroidCam…) that show a placeholder, not a face. So:
 * use the device the user picked; otherwise the first physical one; otherwise the default.
 * Labels are only readable after permission is granted.
 */
const Devices = {
  VIRTUAL: /virtual|obs\b|iriun|droidcam|snap camera|manycam|xsplit|epoccam|\bndi\b|camo\b|vb-audio|cable output|voicemeeter|stereo mix/i,
  KEYS: { videoinput: 'ee_camera_id', audioinput: 'ee_mic_id' },

  async list(kind) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return [];
    const all = await navigator.mediaDevices.enumerateDevices();
    // Drop Chrome's "default"/"communications" aliases: they duplicate a real entry.
    return all.filter(d => d.kind === kind && d.deviceId && d.deviceId !== 'default' && d.deviceId !== 'communications');
  },

  isVirtual(label) { return Devices.VIRTUAL.test(label || ''); },

  saved(kind) { try { return localStorage.getItem(Devices.KEYS[kind]) || ''; } catch { return ''; } },
  save(kind, id) { try { id ? localStorage.setItem(Devices.KEYS[kind], id) : localStorage.removeItem(Devices.KEYS[kind]); } catch {} },

  /** deviceId to use, or '' to let the browser choose. */
  async pick(kind) {
    const list = await Devices.list(kind);
    const saved = Devices.saved(kind);
    if (saved && list.some(d => d.deviceId === saved)) return saved;
    if (!list.some(d => d.label)) return '';                     // no permission yet: labels hidden
    // Choose explicitly: left to itself, Chrome may use its own preferred device, which can
    // be a virtual one (seen in testing: a VB-Audio cable as the mic, so no voice at all).
    if (kind === 'audioinput') {
      // The operating system's default mic, if it's a real one.
      const all = await navigator.mediaDevices.enumerateDevices();
      const def = all.find(d => d.kind === kind && d.deviceId === 'default');
      const name = def ? def.label.replace(/^Default - /, '') : '';
      const sysDefault = list.find(d => d.label === name);
      if (sysDefault && !Devices.isVirtual(sysDefault.label)) return sysDefault.deviceId;
    }
    const real = list.find(d => !Devices.isVirtual(d.label));
    return real ? real.deviceId : '';
  },

  /** getUserMedia constraints for the picked devices. */
  async constraints({ video = true, audio = true } = {}) {
    const [cam, mic] = await Promise.all([video ? Devices.pick('videoinput') : '', audio ? Devices.pick('audioinput') : '']);
    const v = video && { width: { ideal: 640 }, height: { ideal: 480 }, ...(cam ? { deviceId: { exact: cam } } : { facingMode: 'user' }) };
    const a = audio && (mic ? { deviceId: { exact: mic } } : true);
    return { video: v || false, audio: a || false };
  },

  /**
   * getUserMedia with the picked devices. Before permission the browser chooses; once
   * labels are readable, swap a virtual camera for a physical one. A saved device that has
   * been unplugged is forgotten instead of failing.
   */
  async open({ video = true, audio = true } = {}) {
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia(await Devices.constraints({ video, audio }));
    } catch (e) {
      if (e.name !== 'OverconstrainedError' && e.name !== 'NotFoundError') throw e;
      Devices.save('videoinput', ''); Devices.save('audioinput', '');
      stream = await navigator.mediaDevices.getUserMedia(await Devices.constraints({ video, audio }));
    }
    // First run: permission was only just granted, so the browser chose. Now that names are
    // readable, re-open if it chose differently from our pick (e.g. a virtual camera or mic).
    const wrong = async (kind, track) => {
      if (!track || Devices.saved(kind)) return false;
      const want = await Devices.pick(kind);
      return !!want && want !== track.getSettings().deviceId;
    };
    if ((video && await wrong('videoinput', stream.getVideoTracks()[0])) ||
        (audio && await wrong('audioinput', stream.getAudioTracks()[0]))) {
      stream.getTracks().forEach(t => t.stop());
      stream = await navigator.mediaDevices.getUserMedia(await Devices.constraints({ video, audio }));
    }
    return stream;
  },
};

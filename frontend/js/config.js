/**
 * EmotionEcho — Configuration
 * Centralised constants for the entire frontend.
 */

const CONFIG = {
  /** FastAPI backend base URL — change for production.
   *  Dev override: localStorage.setItem('ee_api_base', 'http://localhost:8010') */
  API_BASE: (() => {
    try { return localStorage.getItem('ee_api_base') || 'http://localhost:8000'; }
    catch { return 'http://localhost:8000'; }
  })(),

  /** Endpoints */
  ENDPOINTS: {
    health:         '/health',
    emotionDetect:  '/emotion/detect',
    emotionRealtime:'/emotion/realtime',
    chatMessage:    '/chat/message',
    chatWrapup:     '/chat/wrapup',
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
    case 'offline': return "Can't reach the EmotionEcho server. Is it running?";
    case 'http':
      if (err.status === 429) return err.retryAfter
        ? `Gemini's rate limit was hit. Try again in about ${err.retryAfter}s.`
        : "Gemini's rate limit was hit. Give it a minute.";
      if (err.status === 422) return "That message couldn't be sent (it may be too long).";
      return err.message;
    default: return (err && err.message) || 'Something went wrong.';
  }
}

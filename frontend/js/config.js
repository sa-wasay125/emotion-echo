/**
 * EmotionEcho — Configuration
 * Centralised constants for the entire frontend.
 */

const CONFIG = {
  /** FastAPI backend base URL — change for production */
  API_BASE: 'http://localhost:8000',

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

  /** Emoji glyphs per emotion */
  EMOTION_GLYPHS: {
    happy:    '😊',
    sad:      '😢',
    angry:    '😠',
    fearful:  '😨',
    disgust:  '🤢',
    surprised:'😲',
    neutral:  '😐',
  },

  /** CSS class per emotion (for colour coding) */
  EMOTION_CLASS: {
    happy:    'emo-happy',
    sad:      'emo-sad',
    angry:    'emo-angry',
    fearful:  'emo-fearful',
    disgust:  'emo-disgust',
    surprised:'emo-surprised',
    neutral:  'emo-neutral',
  },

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

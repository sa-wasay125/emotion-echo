/**
 * EmotionEcho — Session Service
 * Generates and persists a session ID for the current browser session.
 */

const session = (() => {
  const KEY = 'emotionecho_session_id';

  function generate() {
    return 'ee-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 8);
  }

  let _id = localStorage.getItem(KEY);
  if (!_id) {
    _id = generate();
    localStorage.setItem(KEY, _id);
  }

  return {
    get id() { return _id; },

    reset() {
      _id = generate();
      localStorage.setItem(KEY, _id);
      return _id;
    }
  };
})();

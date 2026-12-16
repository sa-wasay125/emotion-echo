/**
 * EmotionEcho — Session Service
 * The session's id, plus its state: the server keeps nothing between requests (it runs as
 * serverless functions), so the browser holds the session's mood history, conversation and
 * milestones, sends them with each call and keeps the updated copy that comes back.
 *
 * Calls that change the state run one at a time (sync), so a slow chat reply can't
 * overwrite a mood reading that landed while it was in flight.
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
  let _state = null;            // null = new session; the server starts one from scratch
  let _queue = Promise.resolve();

  return {
    get id() { return _id; },
    get state() { return _state; },

    reset() {
      _id = generate();
      _state = null;
      localStorage.setItem(KEY, _id);
      return _id;
    },

    /**
     * Run a request that reads and updates the session, after any already running.
     * fn(state) returns the response body; its `state`, if any, becomes the new state.
     * A request from a session that has since been reset doesn't touch the new one.
     */
    sync(fn) {
      const forId = _id;
      const run = _queue.then(async () => {
        const data = await fn(_state);
        if (forId === _id && data && data.state) _state = data.state;
        return data;
      });
      _queue = run.catch(() => {});
      return run;
    },
  };
})();

/**
 * EmotionEcho — Chat Service (Day-5 layout)
 * Manages POST /chat/message calls and message rendering into the
 * floating chat panel. Talks to app.js via window.onSamReply().
 */

const chatService = (() => {
  /* ── DOM ─────────────────────────────────────────────────────── */
  const container   = document.getElementById('chatMessages');
  const input       = document.getElementById('chatInput');
  const sendBtn     = document.getElementById('sendBtn');
  const typing      = document.getElementById('typingBubble');
  const ribbon      = document.getElementById('emotionRibbon');

  let messageCount = 0;
  let opening = '';   // buddy greeting, sent with the first message only
  let onMessageReceived = () => {};

  /* ── Helpers ─────────────────────────────────────────────────── */
  function scrollToBottom() {
    if (container) container.scrollTop = container.scrollHeight;
  }

  function timestamp() {
    return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;')
      .replace(/\n/g, '<br>');
  }

  /** role: 'user' | 'assistant' | 'system' */
  function appendMessage(role, content, meta = '') {
    const wrap = document.createElement('div');
    wrap.className = `msg ${role}`;
    wrap.innerHTML = `
      <div class="msg-bubble">${escapeHtml(content)}</div>
      ${meta ? `<div class="msg-time">${meta}</div>` : ''}
    `;
    // Keep the typing bubble pinned to the bottom.
    if (typing && typing.parentNode === container) container.insertBefore(wrap, typing);
    else container.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function showTyping(on) {
    if (!typing) return;
    typing.classList.toggle('visible', on);
    if (on) scrollToBottom();
  }

  function updateRibbon(current, trend) {
    if (!ribbon || !current) return;   // no mood reads yet — nothing honest to show
    const trendText = { improving: 'lifting', worsening: 'dipping', stable: 'steady' };
    const parts = [];
    if (current) parts.push(current);
    if (trend)   parts.push(trendText[trend] || trend);
    if (parts.length) {
      ribbon.textContent = 'Reading you as ' + parts.join(' · ');
      ribbon.classList.add('visible');
    }
  }

  /* ── Input wiring ────────────────────────────────────────────── */
  if (input) {
    input.addEventListener('input', () => {
      if (sendBtn) sendBtn.disabled = input.disabled || input.value.trim().length === 0;
    });
    input.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (!input.disabled && input.value.trim()) send();
      }
    });
  }
  if (sendBtn) sendBtn.addEventListener('click', () => { if (input.value.trim()) send(); });

  /* ── Send ─────────────────────────────────────────────────────── */
  async function send() {
    const text = input.value.trim();
    if (!text) return;

    appendMessage('user', text, timestamp());
    messageCount++;

    input.value = '';
    if (sendBtn) sendBtn.disabled = true;

    showTyping(true);

    try {
      const resp = await fetch(CONFIG.API_BASE + CONFIG.ENDPOINTS.chatMessage, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id:   session.id,
          user_message: text,
          buddy_name:   localStorage.getItem('ee_avatar_name') || 'Sam',
          buddy_vibe:   localStorage.getItem('ee_avatar_vibe') || '',
          user_name:    localStorage.getItem('ee_user_name') || 'friend',
          opening_line: opening,
        }),
      });
      opening = '';   // the backend has it in the session history now

      showTyping(false);

      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        const detail = err.detail || resp.statusText || 'Chat error';
        if (resp.status === 429) {
          const wait = resp.headers.get('Retry-After');
          throw new Error(
            wait
              ? `Gemini quota/rate limit — try again in ~${wait}s.`
              : 'Gemini quota/rate limit — wait a few minutes or enable billing.'
          );
        }
        throw new Error(typeof detail === 'string' ? detail : 'Chat error');
      }

      const data = await resp.json();
      const reply = data.reply ?? '…';

      appendMessage('assistant', reply, timestamp());
      messageCount++;

      // Notify app.js so Sam "speaks" (voice + lip-sync) and unread updates.
      if (typeof window.onSamReply === 'function') window.onSamReply(reply);

      if (data.emotion_context) {
        updateRibbon(data.emotion_context.current, data.emotion_context.trend);
      }
      // Day 10 — Sam's reply already acknowledges the milestone (backend prompt);
      // app.js offers the wrap-up / keep-talking choice.
      if (data.feeling_better && typeof window.onFeelingBetter === 'function') {
        window.onFeelingBetter('chat');
      }

      onMessageReceived({ sent: text, reply, emotionContext: data.emotion_context });

    } catch (err) {
      showTyping(false);
      appendMessage('system', 'Message failed: ' + (err.message || 'network error'));
    }
  }

  /* ── Public API ──────────────────────────────────────────────── */
  return {
    get messageCount() { return messageCount; },
    onMessageReceived(fn) { onMessageReceived = fn; },

    enable()  { if (input) input.disabled = false; },
    disable() { if (input) input.disabled = true; if (sendBtn) sendBtn.disabled = true; },

    appendSystem(text) { appendMessage('system', text); },
    /** The buddy's greeting for this session; sent once with the first message. */
    setOpening(text) { opening = text || ''; },
    appendAssistant(text) { appendMessage('assistant', text, timestamp()); messageCount++; },

    /** Inline choice chips under the latest message. options: [{label, primary, onPick}] */
    appendChoices(options) {
      const wrap = document.createElement('div');
      wrap.className = 'msg system choice-row';
      options.forEach(opt => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'choice-chip' + (opt.primary ? ' primary' : '');
        b.textContent = opt.label;
        b.addEventListener('click', () => {
          wrap.remove();
          opt.onPick && opt.onPick();
        });
        wrap.appendChild(b);
      });
      if (typing && typing.parentNode === container) container.insertBefore(wrap, typing);
      else container.appendChild(wrap);
      scrollToBottom();
      return wrap;
    },
  };
})();

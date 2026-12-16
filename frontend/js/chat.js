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
  const MAX_CHARS   = 2000;   // matches the backend limit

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
  let sending = false;
  async function send(retryText, spokenText) {
    const text = spokenText || retryText || input.value.trim();
    if (!text || sending) return;
    if (text.length > MAX_CHARS) {
      appendMessage('system', `That's a long one. Keep it under ${MAX_CHARS} characters.`);
      return;
    }
    sending = true;
    // Only the latest failed message keeps a retry button.
    container.querySelectorAll('.retry-row').forEach(r => r.remove());

    if (!retryText) {
      appendMessage('user', text, timestamp());
      messageCount++;
      if (!spokenText) input.value = '';
    }
    if (sendBtn) sendBtn.disabled = true;

    showTyping(true);

    let data;
    try {
      data = await session.sync(state => apiFetch(CONFIG.ENDPOINTS.chatMessage, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id:   session.id,
          state,
          user_message: text,
          buddy_name:   localStorage.getItem('ee_avatar_name') || 'Sam',
          buddy_vibe:   localStorage.getItem('ee_avatar_vibe') || '',
          user_name:    localStorage.getItem('ee_user_name') || 'friend',
          opening_line: opening,
        }),
      }, 30000));
      opening = '';   // the backend has it in the session history now
    } catch (err) {
      showTyping(false);
      sending = false;
      appendMessage('system', "Your message didn't go through. " + friendlyError(err));
      // Rate limits and a missing key won't fix themselves in a second; everything else can be retried.
      if (!(err.kind === 'http' && (err.status === 503 || err.status === 400 || err.status === 422))) {
        chatService.appendChoices([{ label: 'Try again', primary: true, onPick: () => { if (!input.disabled) send(text); } }])
          .classList.add('retry-row');
      }
      if (typeof window.onChatFailed === 'function') window.onChatFailed();
      return;
    }
    sending = false;
    showTyping(false);
    renderReply(data, text);
  }

  /** Show the buddy's reply and fire the app hooks (shared by typed and spoken turns). */
  function renderReply(data, text) {
    try {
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
      console.error('Rendering reply failed', err);
    }
  }

  /** Call mode: one spoken turn (WAV). The server transcribes it and replies. */
  async function sendVoice(wav) {
    if (sending) return;
    sending = true;
    container.querySelectorAll('.retry-row').forEach(r => r.remove());
    showTyping(true);
    const form = new FormData();
    form.append('session_id', session.id);
    form.append('audio', wav, 'turn.wav');
    form.append('buddy_name', localStorage.getItem('ee_avatar_name') || 'Sam');
    form.append('buddy_vibe', localStorage.getItem('ee_avatar_vibe') || '');
    form.append('user_name', localStorage.getItem('ee_user_name') || 'friend');
    form.append('opening_line', opening);
    let data;
    try {
      data = await session.sync(state => {
        if (state) form.append('state', JSON.stringify(state));
        return apiFetch(CONFIG.ENDPOINTS.chatVoice, { method: 'POST', body: form }, 30000);
      });
    } catch (err) {
      showTyping(false);
      sending = false;
      appendMessage('system', "Didn't get that through. " + friendlyError(err));
      if (typeof window.onChatFailed === 'function') window.onChatFailed();
      return;
    }
    sending = false;
    showTyping(false);
    if (!data.transcript) {   // nothing intelligible: just listen again
      if (typeof window.onVoiceEmpty === 'function') window.onVoiceEmpty();
      return;
    }
    opening = '';
    appendMessage('user', data.transcript, timestamp());
    messageCount++;
    if (typeof window.onVoiceHeard === 'function') window.onVoiceHeard(data.transcript);
    renderReply(data, data.transcript);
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
    /** Call mode: send what the user said out loud. */
    sendSpoken(text) { send(null, text); },
    sendVoice,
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

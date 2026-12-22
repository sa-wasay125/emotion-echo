// ── Onboarding guard ──
if (!localStorage.getItem('ee_onboarding_done')) {
  window.location.href = 'onboarding.html';
}

// ── Buddy info ──
const _buddyName  = localStorage.getItem('ee_avatar_name')  || 'Sam';
const _userName   = localStorage.getItem('ee_user_name')    || 'there';

// Each buddy has its own colour (onboarding); tints Sam's tile + avatar.
document.documentElement.style.setProperty('--buddy', currentBuddy().color);

// Show buddy in header
const _bl = document.getElementById('buddyLabel');
if (_bl) _bl.textContent = _buddyName;

// Show user name label
const _ul = document.getElementById('userName');
if (_ul) _ul.textContent = _userName;

// Show Sam label
const _sl = document.getElementById('samLabel');
if (_sl) _sl.textContent = _buddyName;
const _nct = document.getElementById('noCameraText');
if (_nct) _nct.textContent = `Your camera is off. Start a session so ${_buddyName} can see how you're doing.`;

// Profile link: your initial; leaving mid-session skips the wrap-up, so confirm.
const _pi = document.getElementById('profileInitial');
if (_pi) _pi.textContent = (_userName.trim().charAt(0) || '?').toUpperCase();
const _pl = document.getElementById('profileLink');
if (_pl) _pl.addEventListener('click', e => {
  if ((sessionActive || sessionStarting) &&
      !confirm("Leave this session? It ends without a wrap-up and won't be saved to your history.")) {
    e.preventDefault();
  }
});

// ── Init avatar ──
Avatar.init('avatarContainer');

// ── Session state ──
let sessionActive = false;
let sessionStarting = false;
let sessionStartedAt = 0;
let sessionEnding = false;
let feelingBetterOffered = false;

// ── Chat panel toggle ──
const chatPanel  = document.getElementById('chatPanel');
const chatToggle = document.getElementById('chatToggle');
const chatUnread = document.getElementById('chatUnread');
let unreadCount  = 0;
let chatOpen     = false;
// Closed panel is invisible: keep it out of Tab order and screen readers too.
chatPanel.inert = true;
chatToggle.setAttribute('aria-expanded', 'false');
chatToggle.setAttribute('aria-controls', 'chatPanel');

chatToggle.addEventListener('click', () => {
  chatOpen = !chatOpen;
  const focusWasInside = chatPanel.contains(document.activeElement);
  chatPanel.classList.toggle('open', chatOpen);
  chatPanel.inert = !chatOpen;
  chatToggle.setAttribute('aria-expanded', String(chatOpen));
  if (!chatOpen && focusWasInside) chatToggle.focus();   // don't strand focus in a hidden panel
  if (chatOpen) {
    unreadCount = 0;
    chatUnread.classList.remove('visible');
    chatUnread.textContent = '0';
    // scroll to bottom
    const msgs = document.getElementById('chatMessages');
    if (msgs) msgs.scrollTop = msgs.scrollHeight;
  }
  chatToggle.classList.toggle('on', chatOpen);
});
const chatClose = document.getElementById('chatClose');
if (chatClose) chatClose.addEventListener('click', () => { if (chatOpen) chatToggle.click(); });

function openChat() {
  if (chatOpen) return;
  chatToggle.click();
}

// Expose for chat.js to increment unread
window.incrementUnread = () => {
  if (chatOpen) return;
  unreadCount++;
  chatUnread.textContent = unreadCount;
  chatUnread.classList.add('visible');
};

// ── Sam speaking (voice + avatar lip-sync) ──
const samSpeaking = document.getElementById('samSpeaking');
function samTalkStart() {
  Avatar.startTalking();
  if (samSpeaking) samSpeaking.classList.add('visible');
}
function samTalkStop() {
  Avatar.stopTalking();
  if (samSpeaking) samSpeaking.classList.remove('visible');
}

/**
 * Speak a line as the buddy; lip-syncs to audio, or falls back to a timed pulse.
 * onStart runs when sound starts, onDone when it finishes. In a call the mic is freed first: on a phone with a
 * Bluetooth headset an open mic keeps the headset in phone-call mode, where this voice
 * can't be heard, and switching back takes a moment.
 */
const BT_SETTLE_MS = 700;
let speakToken = 0;
function speakAsSam(text, onDone, onStart) {
  const my = ++speakToken;
  const done = () => {
    if (my !== speakToken) return;
    samTalkStop();
    if (talkState === 'speaking') setTalk('off');
    if (onDone) onDone();
  };
  if (listener.hearing) { done(); return; }   // never talk over someone mid-sentence
  listener.release();
  const wait = voice.isMobile ? Math.max(0, BT_SETTLE_MS - listener.closedAgo) : 0;
  setTimeout(() => {
    if (my !== speakToken) return;
    const started = () => { samTalkStart(); if (onStart) onStart(); };
    const willSpeak = typeof voice !== 'undefined' && voice.speak(text, { onStart: started, onEnd: done });
    if (willSpeak) { if (sessionActive && callMode() === 'call') setTalk('speaking'); return; }
    // Muted or TTS unavailable: pulse the mouth for a believable beat.
    started();
    const ms = Math.min(4000, 1200 + (text ? String(text).length * 22 : 1800));
    setTimeout(done, ms);
  }, wait);
}

// Buddy replied: bump unread if the panel is closed, and speak it aloud.
window.onSamReply = (text) => {
  if (!chatOpen && callMode() === 'chat') window.incrementUnread();
  speakAsSam(text || '', () => resumeListening());
};

// ── Call or chat: chosen when a session starts ──
const MODE_KEY = 'ee_mode';
const caption  = document.getElementById('callCaption');
function callMode() {
  return (localStorage.getItem(MODE_KEY) === 'call' && listener.supported) ? 'call' : 'chat';
}
function setCaption(text, state) {
  if (!caption) return;
  caption.hidden = !text;
  caption.textContent = text || '';
  caption.dataset.state = state || '';
}

// Call mode is hands-free, like a phone call: just talk, and the buddy answers when you
// pause. The mic and the buddy's voice take turns, so it never hears itself. The status
// chip says whose turn it is; tapping it (or Space) is optional: it sends what you've said
// right away, or cuts the buddy off so you can talk.
const talkBtn = document.getElementById('talkBtn');
let talkState = 'off';
function setTalk(state) {
  talkState = state;
  if (!talkBtn) return;
  talkBtn.hidden = state === 'off';
  talkBtn.dataset.state = state;
  talkBtn.disabled = state === 'busy';
  const label = {
    listening: 'Listening… just talk',
    hearing:   'Hearing you… tap to send now',
    busy:      `${_buddyName} is thinking…`,
    speaking:  `${_buddyName} is talking · tap to cut in`,
  }[state] || '';
  talkBtn.querySelector('.talk-label').textContent = label;
  talkBtn.setAttribute('aria-label', {
    hearing: 'Send what you said now', speaking: `Interrupt ${_buddyName}`,
  }[state] || label);
}
/** Your turn: open the mic and listen. */
function resumeListening(keepCaption) {
  if (!sessionActive || callMode() !== 'call') return;
  if (talkState === 'busy' || listener.listening) return;
  if (voice.speaking) return;   // it resumes when the buddy finishes
  if (!keepCaption && caption && caption.dataset.state !== 'heard') setCaption('');
  setTalk('listening');
  listener.start();
}
function talkPressed() {
  if (!sessionActive || callMode() !== 'call') return;
  if (talkState === 'hearing') { listener.finish(); return; }
  if (talkState === 'speaking') {
    // Cutting in, like on a real call: stop the buddy and listen.
    speakToken++;
    voice.cancel();
    samTalkStop();
    setTalk('off');
    resumeListening();
  }
}
if (talkBtn) talkBtn.addEventListener('click', talkPressed);
document.addEventListener('keydown', e => {
  if (e.code !== 'Space' || callMode() !== 'call' || !sessionActive || e.repeat) return;
  const t = e.target;
  if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT|BUTTON)$/.test(t.tagName))) return;
  e.preventDefault();
  talkPressed();
});
listener.on({
  onSpeechStart: () => { setTalk('hearing'); setCaption('Hearing you…', 'hearing'); },
  onBlip: () => { if (talkState === 'hearing') setTalk('listening'); },
  onFinal: (wav, samples) => {
    setTalk('busy');
    setCaption(`${_buddyName} is thinking…`, 'thinking');
    emotionService.addVoiceTurn(samples);   // the tone of your voice, for the next mood reading
    chatService.sendVoice(wav);
  },
  onSilentMic: () => {
    if (!sessionActive) return;
    chatService.appendSystem("Your microphone is sending pure silence: it may be muted, or a virtual device. "
      + "Check your mic and start the session again, or type instead.");
    openChat();
  },
  onError: msg => {
    if (!sessionActive) return;
    chatService.appendSystem(msg);
    localStorage.setItem(MODE_KEY, 'chat');
    applyMode();
    openChat();
  },
});
// The reply is in: show what was heard; the buddy speaks next, then it's your turn again.
window.onVoiceHeard = t => { setCaption(`“${t}”`, 'heard'); setTalk('off'); };
window.onVoiceEmpty = () => { setTalk('off'); setCaption("Didn't catch that. Go ahead, I'm listening.", 'listening'); resumeListening(true); };
window.onChatFailed = () => { if (callMode() === 'call') { setTalk('off'); resumeListening(true); } };
function applyMode() {
  const call = callMode() === 'call';
  document.body.classList.toggle('in-call', sessionActive && call);
  if (!sessionActive) { listener.release(); setTalk('off'); setCaption(''); return; }
  if (call) {
    if (typeof voice !== 'undefined' && !voice.enabled) { voice.setEnabled(true); renderVoiceBtn(); }
    resumeListening();
  } else {
    listener.release();
    setTalk('off');
    setCaption('');
  }
}

// ── Start: pick a call or a chat ──
const modeSheet = document.getElementById('modeSheet');
function openModeSheet() {
  if (!modeSheet) { startSession(); return; }
  const callBtn = document.getElementById('pickCall');
  if (callBtn) {
    callBtn.disabled = !listener.supported;
    const note = callBtn.querySelector('.pick-note');
    if (note && !listener.supported) note.textContent = 'Needs a browser with mic support';
  }
  const title = document.getElementById('msTitle');
  if (title) title.textContent = `How do you want to talk with ${_buddyName}?`;
  const hasPick = !!localStorage.getItem(MODE_KEY);
  modeSheet.querySelectorAll('[data-mode]').forEach(b => b.classList.toggle('last', hasPick && b.dataset.mode === callMode()));
  modeSheet.hidden = false;
  requestAnimationFrame(() => modeSheet.classList.add('open'));
  const first = modeSheet.querySelector(`[data-mode="${callMode()}"]`) || modeSheet.querySelector('[data-mode]');
  if (first) first.focus();
}
function closeModeSheet() {
  if (!modeSheet) return;
  modeSheet.classList.remove('open');
  modeSheet.hidden = true;
  sessionBtn.focus();
}
if (modeSheet) {
  modeSheet.querySelectorAll('[data-mode]').forEach(b => b.addEventListener('click', () => {
    localStorage.setItem(MODE_KEY, b.dataset.mode);
    // Phones only let a page speak if a tap started it: unlock the voice inside this tap.
    if (typeof voice !== 'undefined') voice.unlock();
    closeModeSheet();
    startSession();
  }));
  modeSheet.addEventListener('click', e => { if (e.target === modeSheet) closeModeSheet(); });
  const cancel = document.getElementById('modeCancel');
  if (cancel) cancel.addEventListener('click', closeModeSheet);
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !modeSheet.hidden) closeModeSheet(); });
}

// ── Voice mute toggle ──
const voiceBtn = document.getElementById('voiceBtn');
function renderVoiceBtn() {
  if (!voiceBtn) return;
  const vOk = typeof voice !== 'undefined' && voice.supported;
  const on  = vOk && voice.enabled;
  voiceBtn.classList.toggle('on', on);
  voiceBtn.disabled = !vOk;
  voiceBtn.setAttribute('aria-pressed', String(on));
  const tip = !vOk ? 'Voice not supported here' : on ? `${_buddyName} speaks aloud` : `${_buddyName} is muted`;
  voiceBtn.dataset.tip = tip;
  voiceBtn.setAttribute('aria-label', tip);
}
if (voiceBtn) voiceBtn.addEventListener('click', () => {
  if (typeof voice === 'undefined' || !voice.supported) return;
  voice.toggle();
  renderVoiceBtn();
});
renderVoiceBtn();

// ── Sense buttons ──
const faceBtn  = document.getElementById('faceBtn');
const audioBtn = document.getElementById('audioBtn');

if (faceBtn) faceBtn.addEventListener('click', () => {
  faceBtn.classList.toggle('on');
  emotionService.setFaceEnabled(faceBtn.classList.contains('on'));
});
if (audioBtn) audioBtn.addEventListener('click', async () => {
  audioBtn.classList.toggle('on');
  const want = audioBtn.classList.contains('on');
  const got = await emotionService.setAudioEnabled(want);
  if (want && !got) {
    audioBtn.classList.remove('on');
    chatService.appendSystem('Mic unavailable — reading your face only.');
  }
});

// ── Session button ──
const sessionBtn = document.getElementById('sessionBtn');
sessionBtn.addEventListener('click', () => {
  if (sessionEnding || sessionStarting) return;
  if (!sessionActive) openModeSheet();
  else endSession();
});

// ── Keep the screen awake during a session (phones dim and lock mid-call otherwise) ──
let wakeLock = null;
async function holdScreen() {
  if (!sessionActive || !('wakeLock' in navigator) || wakeLock) return;
  try {
    wakeLock = await navigator.wakeLock.request('screen');
    wakeLock.addEventListener('release', () => { wakeLock = null; });
  } catch (_) { /* not allowed here (e.g. battery saver): fine */ }
}
function releaseScreen() { if (wakeLock) { wakeLock.release().catch(() => {}); wakeLock = null; } }
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible') holdScreen(); });

// ── Status helpers ──
let liveLabel = 'Live';   // what the status should say again once a dropped connection is back
function setStatus(label, active) {
  if (active) liveLabel = label;
  const dot  = document.getElementById('statusDot');
  const text = document.getElementById('statusText');
  if (dot)  dot.classList.toggle('active', active);
  if (text) text.textContent = label;
}

// ── Start session ──
async function startSession() {
  if (sessionStarting || sessionActive) return;
  sessionStarting = true;
  closeWrapup();
  sessionActive = true;
  sessionStartedAt = Date.now();
  feelingBetterOffered = false;
  session.reset();
  setStatus('Live', true);
  holdScreen();
  speakToken++;   // a wrap-up note from the last session mustn't carry over
  if (typeof voice !== 'undefined') voice.cancel();
  setTalk('off');
  document.body.classList.toggle('in-call', callMode() === 'call');

  sessionBtn.textContent = 'End session';
  sessionBtn.classList.remove('start');

  // Show controls
  const controls = document.getElementById('sensingControls');
  if (controls) controls.style.display = 'flex';

  // Show emotion pill
  const pill = document.getElementById('emotionPill');
  if (pill) pill.style.display = 'flex';

  // Sensing follows the toggles as shown (Audio starts ON) — previously the mic
  // was never requested unless the user toggled Audio off and on again.
  emotionService.setFaceEnabled(faceBtn ? faceBtn.classList.contains('on') : true);
  emotionService.setAudio(audioBtn ? audioBtn.classList.contains('on') : false);

  let cameraOk = true;
  try {
    const got = await emotionService.startCamera();
    if (audioBtn && got && !got.audio && audioBtn.classList.contains('on')) {
      audioBtn.classList.remove('on');
      chatService.appendSystem('Mic unavailable — reading your face only.');
    }
  } catch (err) {
    cameraOk = false;
    console.warn('Camera unavailable:', err);
  }

  // User may have hit End while the permission prompt was open.
  if (!sessionActive) { sessionStarting = false; emotionService.stopCamera(); return; }

  const noCam = document.getElementById('noCameraMsg');
  if (cameraOk) {
    const video = document.getElementById('videoEl');
    if (video) video.classList.add('active');
    if (noCam) noCam.style.display = 'none';
  } else {
    // Chat-only mode: no camera means no mood reads, but Sam still talks.
    if (controls) controls.style.display = 'none';
    if (pill) pill.style.display = 'none';
    if (noCam) noCam.style.display = 'flex';
    if (_nct) _nct.textContent = `No camera access, so this is a chat-only session. Allow the camera and start again to let ${_buddyName} read your mood.`;
    setStatus('Chat only', true);
    chatService.appendSystem('Camera unavailable — chat-only mode. Allow camera access and restart the session for mood sensing.');
  }

  // Enable chat (send stays disabled until there's text)
  const input = document.getElementById('chatInput');
  const send  = document.getElementById('sendBtn');
  if (input) input.disabled = false;
  if (send)  send.disabled  = !(input && input.value.trim());
  sessionStarting = false;

  // Greeting message + spoken hello
  // Each buddy opens in their own voice (same line onboarding previewed).
  const hello = buddyHello(currentBuddy(), _userName);
  chatService.appendSystem(`${_buddyName} joined.`);
  chatService.appendAssistant(hello);
  chatService.setOpening(hello);
  // Call mode: the buddy greets you out loud, then it's your turn (the mic opens after).
  const isCall = callMode() === 'call';
  if (isCall && typeof voice !== 'undefined' && !voice.enabled) { voice.setEnabled(true); renderVoiceBtn(); }
  if (isCall) setCaption(hello, 'heard');
  // Loading the mood models freezes the page for a few seconds, which would hold the hello
  // back, so mood reading starts once the buddy is heard (or after 5 s regardless).
  const myRun = session.id;
  const startMood = () => { if (cameraOk && sessionActive && session.id === myRun) emotionService.startTracking(); };
  setTimeout(startMood, 5000);
  speakAsSam(hello, () => resumeListening(), startMood);

  // Say so up front if the server can't be reached, rather than on the first failed message.
  apiFetch(CONFIG.ENDPOINTS.health, {}, 15000).then(h => {
    if (!sessionActive) return;
    if (!h.agent_available) chatService.appendSystem("Chat isn't set up on the server (no Gemini API key), so replies won't come through.");
  }).catch(err => {
    if (sessionActive) chatService.appendSystem(friendlyError(err) + " Messages won't send and your mood can't be read until it's back.");
  });

  // Open chat panel
  if (!isCall) setTimeout(openChat, 600);   // in a call, the chat is a transcript you can open
}

// ── End session ──
async function endSession() {
  if (sessionEnding || !sessionActive) return;
  sessionEnding = true;
  sessionActive = false;
  setStatus('Ready', false);
  checkHealth();   // corrects 'Ready' if the server went away during the session

  sessionBtn.textContent = 'Start session';
  sessionBtn.classList.add('start');

  const controls = document.getElementById('sensingControls');
  if (controls) controls.style.display = 'none';

  const pill = document.getElementById('emotionPill');
  if (pill) pill.style.display = 'none';

  const latency = document.getElementById('latencyBadge');
  if (latency) latency.style.display = 'none';

  emotionService.stopTracking();
  speakToken++;
  listener.release();
  setTalk('off');
  setCaption('');
  releaseScreen();
  document.body.classList.remove('in-call');
  emotionService.stopCamera();

  const video = document.getElementById('videoEl');
  if (video) video.classList.remove('active');

  const noCam = document.getElementById('noCameraMsg');
  if (noCam) noCam.style.display = 'flex';
  if (_nct) _nct.textContent = `Your camera is off. Start a session so ${_buddyName} can see how you're doing.`;

  const input = document.getElementById('chatInput');
  const send  = document.getElementById('sendBtn');
  if (input) input.disabled = true;
  if (send)  send.disabled  = true;

  // Stop any in-flight speech + mouth animation
  if (typeof voice !== 'undefined') voice.cancel();
  samTalkStop();

  Avatar.setEmotion('neutral');

  try {
    await showWrapup(session.id);
  } finally {
    sessionEnding = false;
  }
}

// ── Day 10: feeling-better milestone ──
// Fired once per session, from chat (Sam's reply already acknowledged it) or
// from sensors (Sam says it here). Either way the user picks what happens next.
window.onFeelingBetter = (source) => {
  if (!sessionActive || feelingBetterOffered) return;
  feelingBetterOffered = true;

  Avatar.setEmotion('happy', 0.85);

  if (source === 'sensors') {
    const line = `Hey ${_userName}, you seem a bit lighter than earlier — really glad to see that. Want to keep talking, or wrap up for now?`;
    chatService.appendAssistant(line);
    window.onSamReply(line);
  }

  setTimeout(() => {
    if (!sessionActive) return;
    chatService.appendChoices([
      { label: "I'm good — wrap up", primary: true, onPick: () => endSession() },
      { label: 'Keep talking', onPick: () => {
          const input = document.getElementById('chatInput');
          if (input) input.focus();
        } },
    ]);
    openChat();
  }, 500);
};

// ── Day 10: session wrap-up card ──
const wrapupEl = document.getElementById('wrapupOverlay');
const JOURNEY_COPY = {
  improved: 'You came out lighter than you went in.',
  steady:   'A steady one — thanks for checking in.',
  dipped:   'A hard one. Thanks for staying with it.',
};
const JOURNEY_TITLE = {
  improved: `Glad you came by, ${_userName}.`,
  steady:   `Until next time, ${_userName}.`,
  dipped:   `Go easy tonight, ${_userName}.`,
};

function fmtDuration(secs) {
  const m = Math.floor(secs / 60), s = secs % 60;
  return m ? `${m}m ${s.toString().padStart(2, '0')}s` : `${s}s`;
}

function closeWrapup() {
  if (!wrapupEl) return;
  wrapupEl.classList.remove('open');
  wrapupEl.setAttribute('aria-hidden', 'true');
}

function saveSessionHistory(entry) {
  try {
    const KEY = 'ee_session_history';
    let list;
    try { list = JSON.parse(localStorage.getItem(KEY) || '[]'); } catch { list = null; }
    // Corrupt or not a list: start fresh, or every future session would fail to save.
    if (!Array.isArray(list)) list = [];
    list.push(entry);
    localStorage.setItem(KEY, JSON.stringify(list.slice(-30)));
  } catch { /* storage full / blocked — the card still shows */ }
}

function renderWrapup(summary, note) {
  const start = summary.start_mood, end = summary.end_mood;

  document.getElementById('wuStartGlyph').dataset.e  = start || 'neutral';
  document.getElementById('wuStartLabel').textContent = start || 'no read';
  document.getElementById('wuEndGlyph').dataset.e    = end || 'neutral';
  document.getElementById('wuEndLabel').textContent   = end || 'no read';
  document.getElementById('wuTitle').textContent = JOURNEY_TITLE[summary.journey] || JOURNEY_TITLE.steady;
  // No mood reads (camera off / blocked) — the arc would be two empty slots.
  document.getElementById('wuArc').style.display = (start || end) ? '' : 'none';

  const tag = document.getElementById('wuJourney');
  tag.textContent = JOURNEY_COPY[summary.journey] || JOURNEY_COPY.steady;
  tag.className = 'wu-journey ' + (summary.journey || 'steady');

  document.getElementById('wuDuration').textContent = fmtDuration(summary.duration_s || 0);
  document.getElementById('wuMessages').textContent = summary.messages ?? 0;
  document.getElementById('wuScans').textContent    = summary.scans ?? 0;

  // Emotion mix: one stacked bar + legend
  const counts = summary.emotion_counts || {};
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  const bar = document.getElementById('wuMixBar');
  const legend = document.getElementById('wuMixLegend');
  const mixWrap = document.getElementById('wuMix');
  bar.innerHTML = ''; legend.innerHTML = '';
  mixWrap.style.display = total ? '' : 'none';
  CONFIG.EMOTIONS
    .filter(e => counts[e])
    .sort((a, b) => counts[b] - counts[a])
    .forEach(e => {
      const pct = (counts[e] / total) * 100;
      const seg = document.createElement('span');
      seg.className = 'wu-seg ' + (CONFIG.FILL_CLASS[e] || '');
      seg.style.width = pct + '%';
      seg.title = `${e} · ${Math.round(pct)}%`;
      bar.appendChild(seg);
      const li = document.createElement('span');
      li.className = 'wu-legend-item';
      li.innerHTML = `<i class="${CONFIG.FILL_CLASS[e] || ''}"></i>${e}<b>${Math.round(pct)}%</b>`;
      legend.appendChild(li);
    });

  const noteEl = document.getElementById('wuNote');
  noteEl.textContent = note;
  noteEl.classList.remove('loading');
}

async function showWrapup(sessionId) {
  const farewell = () => chatService.appendSystem(`Session ended. ${_buddyName} will be here next time.`);
  if (!wrapupEl) { farewell(); return; }

  // Open immediately in a loading state; Sam's note can take a second or two.
  document.getElementById('wuBuddy').textContent = `A note from ${_buddyName}`;
  document.getElementById('wuTitle').textContent = `Until next time, ${_userName}.`;
  document.getElementById('wuDate').textContent =
    new Date().toLocaleString([], { weekday: 'short', hour: 'numeric', minute: '2-digit' });
  const noteEl = document.getElementById('wuNote');
  noteEl.textContent = `${_buddyName} is putting together a few words…`;
  noteEl.classList.add('loading');
  wrapupEl.classList.add('open');
  wrapupEl.setAttribute('aria-hidden', 'false');

  let data = null, wrapErr = null;
  try {
    data = await session.sync(state => apiFetch(CONFIG.ENDPOINTS.chatWrapup, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: sessionId,
        state,
        buddy_name: _buddyName,
        buddy_vibe: localStorage.getItem('ee_avatar_vibe') || '',
        user_name:  _userName,
        duration_s: Math.round((Date.now() - sessionStartedAt) / 1000),
      }),
    }, 25000));
  } catch (err) { wrapErr = err; }

  const summary = data && data.summary;
  // Nothing happened this session (no scans, no messages) — skip the card.
  if (!summary || (!summary.scans && !summary.messages)) {
    closeWrapup();
    if (wrapErr && chatService.messageCount > 1) {
      // Something did happen, but the server couldn't summarise it: say so instead of pretending.
      chatService.appendSystem(`Session ended. Couldn't reach the server for the wrap-up, so this one wasn't saved to your history. (${friendlyError(wrapErr)})`);
    } else {
      farewell();
    }
    return;
  }

  const note = data.closing_note || `Take care, ${_userName}. I'm here whenever you need me.`;
  renderWrapup(summary, note);
  if (summary.end_mood) Avatar.setEmotion(summary.end_mood, 0.6);
  speakAsSam(note);
  chatService.appendSystem(`Session ended · ${fmtDuration(summary.duration_s || 0)}`);

  saveSessionHistory({
    id: sessionId,
    ended_at: new Date().toISOString(),
    buddy: _buddyName,
    ...summary,
    closing_note: note,
  });
}

if (wrapupEl) {
  document.getElementById('wuClose').addEventListener('click', () => {
    closeWrapup();
    if (typeof voice !== 'undefined') voice.cancel();
    samTalkStop();
  });
  document.getElementById('wuNew').addEventListener('click', () => {
    if (typeof voice !== 'undefined') voice.cancel();
    samTalkStop();
    closeWrapup();
    openModeSheet();
  });
  wrapupEl.addEventListener('click', e => { if (e.target === wrapupEl) document.getElementById('wuClose').click(); });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && wrapupEl.classList.contains('open')) document.getElementById('wuClose').click();
  });
}

// ── Mood models download once (first session), then come from the browser cache ──
window.onModelProgress = (p) => {
  if (!sessionActive || moodModel.ready) return;
  const pillLabel = document.getElementById('pillLabel');
  const pillConf  = document.getElementById('pillConf');
  if (pillLabel) pillLabel.textContent = p < 0.99 ? `getting mood reading ready… ${Math.round(p * 100)}%` : 'starting mood reading…';
  if (pillConf)  pillConf.textContent  = '';
};

// ── No face in frame: say so instead of showing a stale/guessed emotion ──
window.onNoFace = (latencyMs, tooDark) => {
  if (!sessionActive) return;
  const pillGlyph = document.getElementById('pillGlyph');
  const pillLabel = document.getElementById('pillLabel');
  const pillConf  = document.getElementById('pillConf');
  if (pillGlyph) pillGlyph.dataset.e = 'none';
  // A very dark frame isn't "nobody here": say what would actually help.
  if (pillLabel) pillLabel.textContent = tooDark ? 'too dark to see you' : 'no face in view';
  if (pillConf)  pillConf.textContent  = '';
  const lb = document.getElementById('latencyBadge');
  if (lb && latencyMs != null) { lb.style.display = 'block'; lb.textContent = Math.round(latencyMs) + 'ms'; }
};

// ── Update emotion display ──
window.onEmotionUpdate = (emotion, confidence, latencyMs) => {
  if (!sessionActive) return;
  // Update pill
  const pillGlyph = document.getElementById('pillGlyph');
  const pillLabel = document.getElementById('pillLabel');
  const pillConf  = document.getElementById('pillConf');
  if (pillGlyph) pillGlyph.dataset.e = emotion;
  if (pillLabel) pillLabel.textContent = emotion;
  if (pillConf)  pillConf.textContent  = Math.round(confidence * 100) + '%';

  // Update latency
  const lb = document.getElementById('latencyBadge');
  if (lb) {
    lb.style.display = 'block';
    lb.textContent = Math.round(latencyMs) + 'ms';
  }

  // Update avatar expression (intensity scales with confidence)
  Avatar.setEmotion(emotion, confidence);

  // Update Sam's emotion label
  const sel = document.getElementById('samEmotionLabel');
  if (sel) {
    sel.style.display = 'inline';
    const empathyMap = {
      happy:     'enjoying this with you',
      sad:       'right here with you',
      angry:     'hearing you out',
      fearful:   'staying steady with you',
      neutral:   'listening',
      surprised: 'curious what happened',
      disgust:   'with you on that',
    };
    sel.textContent = empathyMap[emotion] || 'listening';
  }

  // Add to emotion trail in header
  addToTrail(emotion);
};

// ── Emotion trail ──
const trailEl = document.getElementById('emotionTrail');
const trailHistory = [];
function addToTrail(emotion) {
  if (!trailEl) return;
  trailHistory.push(emotion);
  if (trailHistory.length > 8) trailHistory.shift();
  trailEl.innerHTML = trailHistory.map(e =>
    `<span class="mood-dot" data-e="${e}" title="${e}"></span>`
  ).join('');
}

// ── Mood-reading trouble (emotion.js reports after 3 failed scans in a row) ──
emotionService.onError(msg => {
  if (!sessionActive) return;
  chatService.appendSystem(`Mood reading stopped working: ${msg} I'll keep trying, and you can keep chatting.`);
});
window.onSensingRecovered = () => {
  if (sessionActive) chatService.appendSystem('Mood reading is working again.');
};

// ── Connection lost / back ──
window.addEventListener('offline', () => {
  setStatus('Offline', false);
  if (sessionActive) chatService.appendSystem("You're offline. Messages and mood reads will fail until you're back.");
});
window.addEventListener('online', () => {
  if (sessionActive) setStatus(liveLabel, true); else checkHealth();
  if (sessionActive) chatService.appendSystem("You're back online.");
});

// ── Health check: says what's actually wrong, and re-checks while models load ──
async function checkHealth(attempt = 0) {
  let h = null, err = null;
  // Free hosting puts the server to sleep; waking it can take up to a minute, so allow a slow first answer.
  try { h = await apiFetch(CONFIG.ENDPOINTS.health, {}, 15000); } catch (e) { err = e; }
  if (sessionActive || sessionStarting) return;
  if (err) {
    setStatus(err.kind === 'http' ? 'Server error' : err.kind === 'timeout' ? 'Connecting…' : 'Server offline', false);
  } else if (!h.agent_available) {
    setStatus('Chat unavailable', false);
  } else {
    setStatus('Ready', false);
    return;
  }
  // Keep checking for ~2 minutes (a sleeping server can take a while to answer).
  if (attempt < 24) setTimeout(() => checkHealth(attempt + 1), 5000);
}
checkHealth();

applyMode();   // nothing is live yet: makes sure the mic is free

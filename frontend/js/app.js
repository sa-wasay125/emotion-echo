// ── Onboarding guard ──
if (!localStorage.getItem('ee_onboarding_done')) {
  window.location.href = 'onboarding.html';
}

// ── Buddy info ──
const _buddyEmoji = localStorage.getItem('ee_avatar_emoji') || '🤝';
const _buddyName  = localStorage.getItem('ee_avatar_name')  || 'Sam';
const _userName   = localStorage.getItem('ee_user_name')    || 'there';

// Show buddy in header
const _bl = document.getElementById('buddyLabel');
if (_bl) _bl.textContent = _buddyEmoji + ' ' + _buddyName;

// Show user name label
const _ul = document.getElementById('userName');
if (_ul) _ul.textContent = _userName;

// Show Sam label
const _sl = document.getElementById('samLabel');
if (_sl) _sl.textContent = _buddyEmoji + ' ' + _buddyName;

// ── Init avatar ──
Avatar.init('avatarContainer');

// ── Session state ──
let sessionActive = false;

// ── Chat panel toggle ──
const chatPanel  = document.getElementById('chatPanel');
const chatToggle = document.getElementById('chatToggle');
const chatUnread = document.getElementById('chatUnread');
let unreadCount  = 0;
let chatOpen     = false;

chatToggle.addEventListener('click', () => {
  chatOpen = !chatOpen;
  chatPanel.classList.toggle('open', chatOpen);
  if (chatOpen) {
    unreadCount = 0;
    chatUnread.classList.remove('visible');
    chatUnread.textContent = '0';
    // scroll to bottom
    const msgs = document.getElementById('chatMessages');
    if (msgs) msgs.scrollTop = msgs.scrollHeight;
  }
});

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

/** Speak a line as Sam; lip-syncs to audio, or falls back to a timed pulse. */
function speakAsSam(text) {
  const willSpeak =
    typeof voice !== 'undefined' &&
    voice.speak(text, { onStart: samTalkStart, onEnd: samTalkStop });

  if (!willSpeak) {
    // Muted or TTS unavailable — pulse the mouth for a believable beat.
    samTalkStart();
    const ms = Math.min(4000, 1200 + (text ? String(text).length * 22 : 1800));
    setTimeout(samTalkStop, ms);
  }
}

// Sam replied: bump unread if the panel is closed, and speak it aloud.
window.onSamReply = (text) => {
  if (!chatOpen) window.incrementUnread();
  speakAsSam(text || '');
};

// ── Voice mute toggle ──
const voiceBtn = document.getElementById('voiceBtn');
function renderVoiceBtn() {
  if (!voiceBtn) return;
  const vOk = typeof voice !== 'undefined' && voice.supported;
  const on  = vOk && voice.enabled;
  voiceBtn.textContent = on ? '🔊' : '🔇';
  voiceBtn.classList.toggle('on', on);
  voiceBtn.disabled = !vOk;
  voiceBtn.title = !vOk
    ? 'Voice not supported in this browser'
    : on ? 'Sam speaks replies aloud — click to mute'
         : 'Sam is muted — click to unmute';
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
if (audioBtn) audioBtn.addEventListener('click', () => {
  audioBtn.classList.toggle('on');
  emotionService.setAudioEnabled(audioBtn.classList.contains('on'));
});

// ── Session button ──
const sessionBtn = document.getElementById('sessionBtn');
sessionBtn.addEventListener('click', () => {
  if (!sessionActive) startSession();
  else endSession();
});

// ── Status helpers ──
function setStatus(label, active) {
  const dot  = document.getElementById('statusDot');
  const text = document.getElementById('statusText');
  if (dot)  dot.classList.toggle('active', active);
  if (text) text.textContent = label;
}

// ── Start session ──
async function startSession() {
  sessionActive = true;
  session.reset();
  setStatus('Sensing…', true);

  sessionBtn.textContent = 'End Session';
  sessionBtn.classList.remove('start');

  // Show controls
  const controls = document.getElementById('sensingControls');
  if (controls) controls.style.display = 'flex';

  // Show emotion pill
  const pill = document.getElementById('emotionPill');
  if (pill) pill.style.display = 'flex';

  // Start camera
  await emotionService.startCamera();

  const video = document.getElementById('videoEl');
  if (video) video.classList.add('active');

  const noCam = document.getElementById('noCameraMsg');
  if (noCam) noCam.style.display = 'none';

  // Start emotion scanning
  emotionService.startTracking();

  // Enable chat
  const input = document.getElementById('chatInput');
  const send  = document.getElementById('sendBtn');
  if (input) input.disabled = false;
  if (send)  send.disabled  = false;

  // Greeting message + spoken hello
  chatService.appendSystem(
    `${_buddyEmoji} ${_buddyName} is online — hey ${_userName}, talk to me whenever.`
  );
  speakAsSam(`Hey ${_userName}, I'm ${_buddyName}. I'm right here — talk to me whenever.`);

  // Open chat panel
  setTimeout(() => {
    chatOpen = true;
    chatPanel.classList.add('open');
  }, 600);
}

// ── End session ──
function endSession() {
  sessionActive = false;
  setStatus('Offline', false);

  sessionBtn.textContent = 'Start Session';
  sessionBtn.classList.add('start');

  const controls = document.getElementById('sensingControls');
  if (controls) controls.style.display = 'none';

  const pill = document.getElementById('emotionPill');
  if (pill) pill.style.display = 'none';

  const latency = document.getElementById('latencyBadge');
  if (latency) latency.style.display = 'none';

  emotionService.stopTracking();
  emotionService.stopCamera();

  const video = document.getElementById('videoEl');
  if (video) video.classList.remove('active');

  const noCam = document.getElementById('noCameraMsg');
  if (noCam) noCam.style.display = 'flex';

  const input = document.getElementById('chatInput');
  const send  = document.getElementById('sendBtn');
  if (input) input.disabled = true;
  if (send)  send.disabled  = true;

  // Stop any in-flight speech + mouth animation
  if (typeof voice !== 'undefined') voice.cancel();
  samTalkStop();

  // Farewell
  const buddyName = _buddyName;
  chatService.appendSystem(
    `Session ended. ${buddyName} will be here next time too 👋`
  );

  Avatar.setEmotion('neutral');
}

// ── Update emotion display ──
window.onEmotionUpdate = (emotion, confidence, latencyMs) => {
  // Update pill
  const glyphs = CONFIG.EMOTION_GLYPHS;
  const pillGlyph = document.getElementById('pillGlyph');
  const pillLabel = document.getElementById('pillLabel');
  const pillConf  = document.getElementById('pillConf');
  if (pillGlyph) pillGlyph.textContent = glyphs[emotion] || '😐';
  if (pillLabel) pillLabel.textContent = emotion;
  if (pillConf)  pillConf.textContent  = Math.round(confidence * 100) + '%';

  // Update latency
  const lb = document.getElementById('latencyBadge');
  if (lb) {
    lb.style.display = 'block';
    lb.textContent = latencyMs + 'ms';
  }

  // Update avatar expression (intensity scales with confidence)
  Avatar.setEmotion(emotion, confidence);

  // Update Sam's emotion label
  const sel = document.getElementById('samEmotionLabel');
  if (sel) {
    sel.style.display = 'block';
    const empathyMap = {
      happy:    'Vibing with you 😊',
      sad:      'Here for you 💙',
      angry:    'Feeling your energy',
      fearful:  'Staying calm with you',
      neutral:  'Present with you',
      surprised:'Oh? Tell me more',
      disgusted:'Heard, that sounds rough',
      disgust:  'Heard, that sounds rough',
    };
    sel.textContent = empathyMap[emotion] || 'Listening…';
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
    `<span title="${e}" style="font-size:0.85rem">${CONFIG.EMOTION_GLYPHS[e] || '😐'}</span>`
  ).join('');
}

// ── Health check ──
(async () => {
  try {
    const r = await fetch(CONFIG.API_BASE + CONFIG.ENDPOINTS.health);
    if (r.ok) setStatus('Ready', false);
  } catch {
    setStatus('Offline', false);
  }
})();

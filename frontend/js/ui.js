/**
 * EmotionEcho — UI Helpers
 * Toast system, emotion card updates, status indicators.
 */

const ui = (() => {
  /* ── DOM refs ───────────────────────────────────────────────── */
  const statusDot    = document.getElementById('statusDot');
  const statusLabel  = document.getElementById('statusLabel');
  const emotionGlyph = document.getElementById('emotionGlyph');
  const emotionName  = document.getElementById('emotionName');
  const confidenceFill = document.getElementById('confidenceFill');
  const confidencePct  = document.getElementById('confidencePct');
  const latencyMs      = document.getElementById('latencyMs');
  const modalityHint   = document.getElementById('modalityHint');
  const toastContainer = document.getElementById('toastContainer');
  const scanRing       = document.getElementById('scanRing');
  const scanLine       = document.getElementById('scanLine');
  const faceIndicator  = document.getElementById('faceIndicator');
  const sessionIdDisplay = document.getElementById('sessionIdDisplay');
  const permissionModal= document.getElementById('permissionModal');

  /* ── Status bar ─────────────────────────────────────────────── */
  function setStatus(state, label) {
    statusDot.className = 'status-dot ' + state;
    statusLabel.textContent = label;
  }

  /* ── Scan animation ─────────────────────────────────────────── */
  function setScanActive(active) {
    scanRing.classList.toggle('active', active);
    scanLine.classList.toggle('active', active);
    faceIndicator.classList.toggle('visible', active);
  }

  /* ── Emotion card ───────────────────────────────────────────── */
  let lastEmotionClass = '';

  function updateEmotionCard(emotion, confidence) {
    const glyph = CONFIG.EMOTION_GLYPHS[emotion] || '◌';
    const cls   = CONFIG.EMOTION_CLASS[emotion] || '';

    // Animate glyph change
    emotionGlyph.style.transform = 'scale(0.6) rotate(-10deg)';
    emotionGlyph.style.opacity   = '0';

    requestAnimationFrame(() => {
      emotionGlyph.textContent  = glyph;
      emotionName.textContent   = emotion;

      // Remove previous emotion class
      if (lastEmotionClass) {
        emotionName.classList.remove(lastEmotionClass);
        emotionGlyph.classList.remove(lastEmotionClass);
        confidenceFill.classList.remove(CONFIG.FILL_CLASS[lastEmotionClass.replace('emo-', '')]);
      }
      lastEmotionClass = cls;
      emotionName.classList.add(cls);

      const fillCls = CONFIG.FILL_CLASS[emotion] || '';
      confidenceFill.className = 'confidence-bar-fill ' + fillCls;

      // Re-animate in
      emotionGlyph.style.transition = 'transform 0.4s cubic-bezier(0.34,1.56,0.64,1), opacity 0.3s';
      emotionGlyph.style.transform  = 'scale(1) rotate(0deg)';
      emotionGlyph.style.opacity    = '1';

      // Confidence bar
      const pct = Math.round(confidence * 100);
      confidenceFill.style.width = pct + '%';
      confidencePct.textContent  = pct + '%';
    });
  }

  /* ── Latency badge (+ fusion / face / audio hint) ───────────── */
  function updateLatency(ms, modality) {
    latencyMs.textContent = Math.round(ms);
    if (!modalityHint) return;
    if (!modality || !modality.mode) {
      modalityHint.textContent = '';
      return;
    }
    const m = modality.mode;
    const parts = [m === 'fusion' ? 'face+audio' : m === 'face_only' ? 'face only' : m === 'audio_only' ? 'audio only' : m];
    if (modality.audioEmotion && (m === 'fusion' || m === 'audio_only')) {
      parts.push('voice:' + modality.audioEmotion);
    }
    modalityHint.textContent = ' · ' + parts.join(' ');
  }

  /* ── Session ID ─────────────────────────────────────────────── */
  function showSessionId(id) {
    sessionIdDisplay.textContent = id;
  }

  /* ── Toast ──────────────────────────────────────────────────── */
  function toast(message, type = '', duration = 3500) {
    const el = document.createElement('div');
    el.className = 'toast ' + type;
    el.textContent = message;
    toastContainer.appendChild(el);

    setTimeout(() => {
      el.style.animation = 'toastOut 0.3s forwards';
      setTimeout(() => el.remove(), 300);
    }, duration);
  }

  /* ── Permission modal ───────────────────────────────────────── */
  function showPermissionModal() {
    permissionModal.classList.remove('hidden');
  }
  function hidePermissionModal() {
    permissionModal.classList.add('hidden');
  }

  /* ── Background orb colour (reacts to emotion) ──────────────── */
  const ORB_COLORS = {
    happy:    ['rgba(245,200,66,0.35)',  'rgba(201,169,110,0.25)'],
    sad:      ['rgba(60,120,200,0.35)',  'rgba(100,160,220,0.2)'],
    angry:    ['rgba(200,60,60,0.35)',   'rgba(220,100,80,0.2)'],
    fearful:  ['rgba(130,80,210,0.4)',   'rgba(160,100,230,0.2)'],
    disgust:  ['rgba(60,160,80,0.3)',    'rgba(100,200,120,0.2)'],
    surprised:['rgba(245,160,60,0.35)', 'rgba(220,190,80,0.2)'],
    neutral:  ['rgba(130,90,200,0.35)', 'rgba(201,169,110,0.25)'],
  };
  function updateAmbience(emotion) {
    const colors = ORB_COLORS[emotion] || ORB_COLORS.neutral;
    const orbs = document.querySelectorAll('.bg-orb');
    if (orbs[0]) orbs[0].style.background = colors[0];
    if (orbs[1]) orbs[1].style.background = colors[1];
  }

  /* ── Public ──────────────────────────────────────────────────── */
  return {
    setStatus,
    setScanActive,
    updateEmotionCard,
    updateLatency,
    showSessionId,
    toast,
    showPermissionModal,
    hidePermissionModal,
    updateAmbience,
  };
})();

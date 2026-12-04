/**
 * EmotionEcho — Avatar (Day 7 expression upgrade)
 * Animated SVG face for the AI buddy.
 *
 * Day 7 adds: smooth morph transitions, confidence-scaled intensity,
 * a "reaction pop" when the detected emotion changes, idle breathing,
 * and a glow pulse — so Sam visibly reacts to detected emotion.
 */

const Avatar = (() => {

  const EXPRESSIONS = {
    neutral:   { brow: 0,   mouth: 'slight',  eyes: 'open',    color: '#7C6FCD' },
    happy:     { brow: -4,  mouth: 'smile',   eyes: 'squint',  color: '#C9A96E' },
    sad:       { brow: 6,   mouth: 'frown',   eyes: 'droop',   color: '#5B8DD9' },
    angry:     { brow: 10,  mouth: 'flat',    eyes: 'narrow',  color: '#D95B5B' },
    fearful:   { brow: 8,   mouth: 'open',    eyes: 'wide',    color: '#9B59B6' },
    fear:      { brow: 8,   mouth: 'open',    eyes: 'wide',    color: '#9B59B6' },
    surprised: { brow: -8,  mouth: 'open',    eyes: 'wide',    color: '#5BA85B' },
    surprise:  { brow: -8,  mouth: 'open',    eyes: 'wide',    color: '#5BA85B' },
    disgusted: { brow: 4,   mouth: 'grimace', eyes: 'narrow',  color: '#8B7355' },
    disgust:   { brow: 4,   mouth: 'grimace', eyes: 'narrow',  color: '#8B7355' },
  };

  let currentExpression = 'neutral';
  let lastEmotion       = 'neutral';
  let lastConfidence     = 1;
  let isTalking         = false;
  let talkInterval      = null;
  let blinkInterval     = null;

  function buildSVG(avatarEmoji) {
    return `
    <svg id="avatarSVG" viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg"
         style="width:100%;height:100%;max-width:320px;max-height:320px;">

      <style>
        #avatarSVG { animation: eeBreathe 4.2s ease-in-out infinite; }
        #avatarGlow {
          transition: stroke .6s ease, r .6s ease;
          animation: eeGlow 4.5s ease-in-out infinite;
        }
        #faceGroup {
          transform-box: fill-box; transform-origin: center center;
          transition: transform .4s cubic-bezier(.34,1.56,.64,1);
        }
        #faceGroup.pop { animation: eePop .55s cubic-bezier(.34,1.56,.64,1); }
        #mouth { transition: d .45s cubic-bezier(.34,1.56,.64,1), stroke .5s ease; }
        #browL, #browR { transition: d .4s ease; }
        #eyeL, #eyeR  { transition: ry .35s ease; }
        #pupilL, #pupilR { transition: cx .7s ease, cy .5s ease; }
        @keyframes eeBreathe { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-1.6%)} }
        @keyframes eeGlow    { 0%,100%{opacity:.38} 50%{opacity:.68} }
        @keyframes eePop     { 0%{transform:scale(1)} 42%{transform:scale(1.06)} 100%{transform:scale(1)} }
        @media (prefers-reduced-motion: reduce) {
          #avatarSVG, #avatarGlow, #faceGroup.pop { animation: none !important; }
        }
      </style>

      <defs>
        <radialGradient id="faceGrad" cx="40%" cy="35%">
          <stop offset="0%" stop-color="#2A2540"/>
          <stop offset="100%" stop-color="#1A1828"/>
        </radialGradient>
      </defs>

      <!-- Glow ring (reacts to emotion colour) -->
      <circle id="avatarGlow" cx="100" cy="100" r="88"
        fill="none" stroke="#7C6FCD" stroke-width="3" opacity="0.4"/>

      <g id="faceGroup">
        <!-- Face base -->
        <circle id="avatarFace" cx="100" cy="100" r="80" fill="url(#faceGrad)" />

        <!-- Left eye -->
        <ellipse id="eyeL" cx="72" cy="90" rx="14" ry="16"
          fill="#1E1C2E" stroke="#7C6FCD" stroke-width="1.5"/>
        <circle id="pupilL" cx="72" cy="90" r="7" fill="#C9A96E"/>
        <circle cx="75" cy="87" r="2.5" fill="white" opacity="0.8"/>
        <rect id="lidL" x="58" y="74" width="28" height="0" fill="#1A1828" rx="4"/>

        <!-- Right eye -->
        <ellipse id="eyeR" cx="128" cy="90" rx="14" ry="16"
          fill="#1E1C2E" stroke="#7C6FCD" stroke-width="1.5"/>
        <circle id="pupilR" cx="128" cy="90" r="7" fill="#C9A96E"/>
        <circle cx="131" cy="87" r="2.5" fill="white" opacity="0.8"/>
        <rect id="lidR" x="114" y="74" width="28" height="0" fill="#1A1828" rx="4"/>

        <!-- Brows -->
        <path id="browL" d="M 56 72 Q 72 66 86 70"
          stroke="#C9A96E" stroke-width="3" fill="none" stroke-linecap="round"/>
        <path id="browR" d="M 114 70 Q 128 66 144 72"
          stroke="#C9A96E" stroke-width="3" fill="none" stroke-linecap="round"/>

        <!-- Mouth -->
        <path id="mouth" d="M 80 130 Q 100 140 120 130"
          stroke="#C9A96E" stroke-width="3" fill="none" stroke-linecap="round"/>

        <!-- Talking dots -->
        <g id="talkDots" opacity="0">
          <circle cx="88"  cy="152" r="4" fill="#C9A96E" opacity="0.6"/>
          <circle cx="100" cy="155" r="5" fill="#C9A96E" opacity="0.8"/>
          <circle cx="112" cy="152" r="4" fill="#C9A96E" opacity="0.6"/>
        </g>
      </g>

      <!-- Emoji overlay (small, corner) -->
      <text x="158" y="52" font-size="22" text-anchor="middle" id="avatarEmoji">${avatarEmoji}</text>
    </svg>`;
  }

  function applyExpression(name, confidence) {
    const expr = EXPRESSIONS[name] || EXPRESSIONS.neutral;
    currentExpression = name;

    const mouth = document.getElementById('mouth');
    const browL = document.getElementById('browL');
    const browR = document.getElementById('browR');
    const glow  = document.getElementById('avatarGlow');
    const eyeL  = document.getElementById('eyeL');
    const eyeR  = document.getElementById('eyeR');

    if (!mouth) return;

    // Confidence scales how strongly the expression reads (0.55–1.0).
    const conf = (typeof confidence === 'number')
      ? Math.max(0, Math.min(1, confidence)) : 1;
    const k = 0.55 + 0.45 * conf;

    // Glow colour (+ a subtle radius bump on confident reads)
    if (glow) {
      glow.setAttribute('stroke', expr.color);
      glow.setAttribute('r', (86 + 4 * conf).toFixed(1));
    }

    // Brows — offset scaled by confidence
    const bY = expr.brow * k;
    if (browL) browL.setAttribute('d', `M 56 ${72 + bY} Q 72 ${66 + bY} 86 ${70 + bY}`);
    if (browR) browR.setAttribute('d', `M 114 ${70 + bY} Q 128 ${66 + bY} 144 ${72 + bY}`);

    // Mouth shapes
    const mouths = {
      smile:   `M 76 128 Q 100 148 124 128`,
      frown:   `M 76 138 Q 100 122 124 138`,
      flat:    `M 80 132 Q 100 132 120 132`,
      slight:  `M 80 130 Q 100 136 120 130`,
      open:    `M 80 128 Q 100 148 120 128`,
      grimace: `M 78 132 Q 100 126 122 132`,
    };
    mouth.setAttribute('d', mouths[expr.mouth] || mouths.slight);

    // Eye openness (wide emotions open further with confidence)
    const base = expr.eyes === 'wide' ? 18 : expr.eyes === 'squint' ? 10 :
                 expr.eyes === 'narrow' ? 8 : expr.eyes === 'droop' ? 14 : 16;
    const eyeRY = expr.eyes === 'wide' ? base + 4 * conf : base;
    if (eyeL) eyeL.setAttribute('ry', eyeRY);
    if (eyeR) eyeR.setAttribute('ry', eyeRY);
  }

  /** Quick scale "pop" when the emotion changes, so reactions feel alive. */
  function popReact() {
    const g = document.getElementById('faceGroup');
    if (!g) return;
    g.classList.remove('pop');
    void g.getBoundingClientRect(); // force reflow to restart the animation
    g.classList.add('pop');
    setTimeout(() => g && g.classList.remove('pop'), 600);
  }

  function blink() {
    const lidL = document.getElementById('lidL');
    const lidR = document.getElementById('lidR');
    if (!lidL || !lidR) return;
    lidL.setAttribute('height', '32');
    lidR.setAttribute('height', '32');
    setTimeout(() => {
      lidL.setAttribute('height', '0');
      lidR.setAttribute('height', '0');
    }, 150);
  }

  function startBlinking() {
    blinkInterval = setInterval(() => {
      blink();
      clearInterval(blinkInterval);
      blinkInterval = setTimeout(() => startBlinking(), 2000 + Math.random() * 4000);
    }, 3000 + Math.random() * 3000);
  }

  function startTalking() {
    if (isTalking) return;
    isTalking = true;
    const dots = document.getElementById('talkDots');
    if (dots) dots.setAttribute('opacity', '1');

    let phase = 0;
    talkInterval = setInterval(() => {
      const mouth = document.getElementById('mouth');
      if (!mouth) return;
      const mouths = ['M 80 128 Q 100 144 120 128', 'M 80 132 Q 100 138 120 132'];
      mouth.setAttribute('d', mouths[phase % 2]);
      phase++;
    }, 180);
  }

  function stopTalking() {
    isTalking = false;
    if (talkInterval) clearInterval(talkInterval);
    const dots = document.getElementById('talkDots');
    if (dots) dots.setAttribute('opacity', '0');
    applyExpression(currentExpression, lastConfidence);
  }

  function init(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    const emoji = localStorage.getItem('ee_avatar_emoji') || '🤝';
    container.innerHTML = buildSVG(emoji);

    applyExpression('neutral', 1);
    setTimeout(() => startBlinking(), 1000);
  }

  /**
   * React to a detected emotion.
   * @param {string} emotion
   * @param {number} [confidence] 0–1, scales expression intensity
   */
  function setEmotion(emotion, confidence) {
    if (typeof confidence === 'number') lastConfidence = confidence;
    if (isTalking) { currentExpression = emotion; return; }
    applyExpression(emotion, lastConfidence);
    if (emotion !== lastEmotion) popReact();
    lastEmotion = emotion;
  }

  return { init, setEmotion, startTalking, stopTalking };
})();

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
    // Ring colours match the theme's muted emotion palette (css/theme.css)
    neutral:   { brow: 0,   mouth: 'slight',  eyes: 'open',    color: '#a39b8d' },
    happy:     { brow: -4,  mouth: 'smile',   eyes: 'squint',  color: '#e0b252' },
    sad:       { brow: 6,   mouth: 'frown',   eyes: 'droop',   color: '#7fa3c7' },
    angry:     { brow: 10,  mouth: 'flat',    eyes: 'narrow',  color: '#cf6b55' },
    fearful:   { brow: 8,   mouth: 'open',    eyes: 'wide',    color: '#a690c4' },
    fear:      { brow: 8,   mouth: 'open',    eyes: 'wide',    color: '#a690c4' },
    surprised: { brow: -8,  mouth: 'open',    eyes: 'wide',    color: '#e39a5b' },
    surprise:  { brow: -8,  mouth: 'open',    eyes: 'wide',    color: '#e39a5b' },
    disgusted: { brow: 4,   mouth: 'grimace', eyes: 'narrow',  color: '#8fae7e' },
    disgust:   { brow: 4,   mouth: 'grimace', eyes: 'narrow',  color: '#8fae7e' },
  };

  let currentExpression = 'neutral';
  let lastEmotion       = 'neutral';
  let lastConfidence     = 1;
  let isTalking         = false;
  let talkInterval      = null;
  let blinkInterval     = null;

  function buildSVG() {
    return `
    <svg id="avatarSVG" viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg"
         style="width:100%;height:100%;">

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
        @keyframes eeGlow    { 0%,100%{opacity:.45} 50%{opacity:.8} }
        .ee-accent { stroke: var(--buddy, #d9875c); }
        .ee-accent-fill { fill: var(--buddy, #d9875c); }
        @keyframes eePop     { 0%{transform:scale(1)} 42%{transform:scale(1.06)} 100%{transform:scale(1)} }
        @media (prefers-reduced-motion: reduce) {
          #avatarSVG, #avatarGlow, #faceGroup.pop { animation: none !important; }
        }
      </style>

      <defs>
        <radialGradient id="faceGrad" cx="40%" cy="35%">
          <stop offset="0%" stop-color="#332c25"/>
          <stop offset="100%" stop-color="#211d18"/>
        </radialGradient>
      </defs>

      <!-- Glow ring (reacts to emotion colour) -->
      <circle id="avatarGlow" cx="100" cy="100" r="88"
        fill="none" stroke="#a39b8d" stroke-width="2" opacity="0.5"/>

      <g id="faceGroup">
        <!-- Face base -->
        <circle id="avatarFace" cx="100" cy="100" r="80" fill="url(#faceGrad)" stroke="rgba(239,230,214,0.08)" stroke-width="1"/>

        <!-- Left eye -->
        <ellipse id="eyeL" cx="72" cy="90" rx="11" ry="16" fill="#efe6d6"/>
        <circle id="pupilL" cx="72" cy="91" r="5.5" fill="#1a1612"/>
        <circle cx="74" cy="88.5" r="1.7" fill="#efe6d6"/>
        <rect id="lidL" x="58" y="74" width="28" height="0" fill="#2a241e" rx="4"/>

        <!-- Right eye -->
        <ellipse id="eyeR" cx="128" cy="90" rx="11" ry="16" fill="#efe6d6"/>
        <circle id="pupilR" cx="128" cy="91" r="5.5" fill="#1a1612"/>
        <circle cx="130" cy="88.5" r="1.7" fill="#efe6d6"/>
        <rect id="lidR" x="114" y="74" width="28" height="0" fill="#2a241e" rx="4"/>

        <!-- Brows -->
        <path id="browL" d="M 56 72 Q 72 66 86 70"
          stroke="#efe6d6" stroke-width="3" fill="none" stroke-linecap="round"/>
        <path id="browR" d="M 114 70 Q 128 66 144 72"
          stroke="#efe6d6" stroke-width="3" fill="none" stroke-linecap="round"/>

        <!-- Mouth -->
        <path id="mouth" d="M 80 130 Q 100 140 120 130"
          stroke="#efe6d6" stroke-width="3" fill="none" stroke-linecap="round"/>

        <!-- Talking dots -->
        <g id="talkDots" opacity="0">
          <circle cx="88"  cy="152" r="4" class="ee-accent-fill" opacity="0.6"/>
          <circle cx="100" cy="155" r="5" class="ee-accent-fill" opacity="0.85"/>
          <circle cx="112" cy="152" r="4" class="ee-accent-fill" opacity="0.6"/>
        </g>
      </g>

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

    container.innerHTML = buildSVG();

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

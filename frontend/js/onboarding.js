/**
 * EmotionEcho — onboarding (Day 12).
 * Five steps: welcome → name → buddy → camera/mic check → ready.
 * Steps are pushed onto browser history so the phone back button moves between them.
 */
(() => {
  const $ = id => document.getElementById(id);
  const steps = [...document.querySelectorAll('.ob-step')];
  const dots = [...document.querySelectorAll('.ob-dot')];
  const LAST = steps.length - 1;

  let current = 0;
  let selected = null;

  // Coming back to onboarding (e.g. after Start over is cancelled midway): prefill.
  const savedName = localStorage.getItem('ee_user_name') || '';
  if (localStorage.getItem('ee_avatar_id')) selected = currentBuddy();

  /* ── Navigation ─────────────────────────────────────────────── */
  function show(n, { push = true } = {}) {
    n = Math.max(0, Math.min(LAST, n));
    if (n === current && push) return;
    // Don't skip ahead past a step that isn't complete (e.g. via history forward).
    if (n >= 2 && !nameValid()) n = 1;
    if (n >= 3 && !selected) n = 2;

    const back = n < current;
    if (current === 3 && n !== 3) stopCheck();
    steps[current].classList.remove('active', 'back');
    current = n;
    const step = steps[n];
    step.classList.toggle('back', back);
    step.classList.add('active');

    dots.forEach((d, i) => { d.classList.toggle('active', i === n); d.classList.toggle('done', i < n); });
    $('progress').setAttribute('aria-valuenow', String(n + 1));

    if (n === 4) buildSummary();
    if (push) history.pushState({ step: n }, '', '#' + n);

    // Focus: the name field on step 1, otherwise the heading (announces the step).
    requestAnimationFrame(() => {
      if (n === 1) $('inputName').focus();
      else step.querySelector('.ob-title').focus({ preventScroll: true });
      window.scrollTo({ top: 0 });
    });
  }

  history.replaceState({ step: 0 }, '', location.pathname);
  window.addEventListener('popstate', e => show(e.state && Number.isInteger(e.state.step) ? e.state.step : 0, { push: false }));

  document.querySelectorAll('[data-go]').forEach(b =>
    b.addEventListener('click', () => {
      const to = Number(b.dataset.go);
      // "Back" buttons go back through history so the browser stack stays in step.
      if (to < current && history.state && history.state.step === current) history.back();
      else show(to);
    }));

  /* ── Step 1 · name ──────────────────────────────────────────── */
  const nameInput = $('inputName');
  nameInput.value = savedName;

  function cleanName(v) {
    return v.replace(/[<>{}\[\]\\`]/g, '').replace(/\s+/g, ' ').trim();
  }
  function nameValid() { return cleanName(nameInput.value).length >= 2; }

  function validateName(showWarn = false) {
    const raw = nameInput.value;
    const v = cleanName(raw);
    const ok = v.length >= 2;
    $('btnNameNext').disabled = !ok;
    const hint = $('nameHint');
    if (raw && /[<>{}\[\]\\`]/.test(raw)) {
      hint.textContent = 'Letters, spaces and simple punctuation only.';
      hint.classList.add('warn');
    } else if (showWarn && !ok) {
      hint.textContent = 'At least 2 characters, please.';
      hint.classList.add('warn');
    } else {
      hint.textContent = ok ? `Nice to meet you, ${v}.` : '';
      hint.classList.remove('warn');
    }
    return ok;
  }
  nameInput.addEventListener('input', () => validateName());
  nameInput.addEventListener('blur', () => nameInput.value && validateName(true));
  $('nameForm').addEventListener('submit', e => {
    e.preventDefault();
    if (validateName(true)) show(2);
  });
  $('btnNameNext').addEventListener('click', () => { if (validateName(true)) show(2); });
  validateName();

  /* ── Step 2 · buddy ─────────────────────────────────────────── */
  const grid = $('avatarGrid');
  const cards = BUDDIES.map(b => {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'avatar-card';
    card.dataset.id = b.id;
    card.setAttribute('role', 'radio');
    card.setAttribute('aria-checked', 'false');
    card.tabIndex = -1;
    card.style.setProperty('--c', b.color);
    const mono = document.createElement('span');
    mono.className = 'monogram';
    mono.textContent = b.name[0];
    const nm = document.createElement('div');
    nm.className = 'avatar-name';
    nm.textContent = b.name;
    const vibe = document.createElement('div');
    vibe.className = 'avatar-vibe';
    vibe.textContent = b.vibe;
    card.append(mono, nm, vibe);
    card.addEventListener('click', () => select(b));
    card.addEventListener('dblclick', () => { select(b); show(3); });
    grid.appendChild(card);
    return card;
  });

  function select(b, focus = false) {
    selected = b;
    cards.forEach(c => {
      const on = c.dataset.id === b.id;
      c.classList.toggle('selected', on);
      c.setAttribute('aria-checked', String(on));
      c.tabIndex = on ? 0 : -1;
      if (on && focus) c.focus();
    });
    const sample = $('sample');
    sample.classList.remove('empty');
    sample.style.setProperty('--c', b.color);
    $('sampleLabel').textContent = `How ${b.name} might say hi`;
    $('sampleText').textContent = buddyHello(b, cleanName(nameInput.value));
    $('btnAvatarNext').disabled = false;
  }

  // Radio-group keyboard: arrows move the choice, Enter continues.
  grid.addEventListener('keydown', e => {
    const i = BUDDIES.findIndex(b => selected && b.id === selected.id);
    const cols = getComputedStyle(grid).gridTemplateColumns.split(' ').length;
    const move = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: cols, ArrowUp: -cols }[e.key];
    if (move) {
      e.preventDefault();
      const next = i < 0 ? 0 : (i + move + BUDDIES.length) % BUDDIES.length;
      select(BUDDIES[next], true);
    } else if (e.key === 'Enter' && selected) {
      e.preventDefault();
      show(3);
    }
  });
  cards[0].tabIndex = 0;   // focusable until something is picked
  if (selected) select(selected);
  $('btnAvatarNext').addEventListener('click', () => show(3));

  /* ── Step 3 · camera + mic check ────────────────────────────── */
  let stream = null, audioCtx = null, raf = 0;
  const meterBars = [...document.querySelectorAll('#meter i')];

  function setCheck(which, state, text) {
    $(which + 'Dot').dataset.s = state;
    $(which + 'Text').textContent = text;
  }

  function describe(err) {
    if (!err) return 'Not available';
    if (err.name === 'NotAllowedError') return 'Blocked. You can allow it from the address bar.';
    if (err.name === 'NotFoundError') return 'None found on this device.';
    if (err.name === 'NotReadableError') return 'In use by another app.';
    if (!window.isSecureContext) return 'Needs a secure (https) connection.';
    return 'Not available';
  }

  async function runCheck() {
    const btn = $('btnCheck');
    btn.disabled = true;
    btn.textContent = 'Checking…';
    stopCheck();
    setCheck('cam', '', 'Asking your browser…');
    setCheck('mic', '', 'Asking your browser…');

    let camErr = null, micErr = null;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      camErr = micErr = { name: 'Unsupported' };
    } else {
      try {
        stream = await Devices.open({ video: true, audio: true });
      } catch (e) {
        camErr = e;
        // Mic and camera are separate permissions; try each alone so one doesn't sink the other.
        try { stream = await Devices.open({ video: true, audio: false }); camErr = null; micErr = e; }
        catch (e2) {
          camErr = e2;
          try { stream = await Devices.open({ video: false, audio: true }); micErr = null; }
          catch (e3) { micErr = e3; }
        }
      }
    }
    if (current !== 3) { stopCheck(); return; }   // user moved on while the prompt was open

    const hasVideo = !!(stream && stream.getVideoTracks().length);
    const hasAudio = !!(stream && stream.getAudioTracks().length);
    if (hasVideo) {
      const v = $('previewVideo');
      v.srcObject = stream;
      v.classList.add('on');
      setCheck('cam', 'ok', 'Working. This is what your buddy sees.');
    } else {
      setCheck('cam', 'no', describe(camErr));
    }
    if (hasAudio) {
      setCheck('mic', 'ok', 'Working. Say something to see the meter move.');
      startMeter(stream);
    } else {
      setCheck('mic', 'no', describe(micErr));
    }

    await fillPickers(stream);

    btn.disabled = false;
    btn.textContent = 'Continue';
    btn.onclick = () => show(4);
    $('btnSkipCheck').textContent = 'Test again';
    $('btnSkipCheck').onclick = runCheck;
  }

  /** Camera / mic dropdowns, shown once permission makes device names readable. */
  async function fillPickers(s) {
    for (const [kind, sel, track] of [
      ['videoinput', $('camSelect'), s && s.getVideoTracks()[0]],
      ['audioinput', $('micSelect'), s && s.getAudioTracks()[0]],
    ]) {
      const list = await Devices.list(kind);
      sel.hidden = !track || list.length < 2;   // nothing to choose between
      if (sel.hidden) continue;
      // The system default reports as 'default'; find the real device behind it by groupId.
      const set = track.getSettings();
      const inUse = list.some(d => d.deviceId === set.deviceId)
        ? set.deviceId
        : (list.find(d => d.groupId && d.groupId === set.groupId) || {}).deviceId;
      sel.innerHTML = '';
      for (const d of list) {
        const o = document.createElement('option');
        o.value = d.deviceId;
        o.textContent = (d.label || 'Unnamed device').replace(/\s*\([0-9a-f]{4}:[0-9a-f]{4}\)$/i, '');
        o.selected = d.deviceId === inUse;
        sel.appendChild(o);
      }
      sel.onchange = () => { Devices.save(kind, sel.value); runCheck(); };
    }
  }

  function startMeter(s) {
    try {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const an = audioCtx.createAnalyser();
      an.fftSize = 512;
      audioCtx.createMediaStreamSource(s).connect(an);
      $('meter').classList.add('on');
      const buf = new Uint8Array(an.fftSize);
      const tick = () => {
        an.getByteTimeDomainData(buf);
        let sum = 0;
        for (const x of buf) { const d = (x - 128) / 128; sum += d * d; }
        const level = Math.min(1, Math.sqrt(sum / buf.length) * 6);
        const lit = Math.round(level * meterBars.length);
        meterBars.forEach((b, i) => {
          b.classList.toggle('lit', i < lit);
          b.style.height = (i < lit ? 6 + i : 3) + 'px';
        });
        raf = requestAnimationFrame(tick);
      };
      tick();
    } catch { /* meter is decoration; the mic still works */ }
  }

  function stopCheck() {
    cancelAnimationFrame(raf);
    if (audioCtx) { audioCtx.close().catch(() => {}); audioCtx = null; }
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    const v = $('previewVideo');
    v.classList.remove('on');
    v.srcObject = null;
    meterBars.forEach(b => { b.classList.remove('lit'); b.style.height = ''; });
    $('meter').classList.remove('on');
  }

  $('btnCheck').onclick = runCheck;
  $('btnSkipCheck').onclick = () => show(4);
  window.addEventListener('pagehide', stopCheck);

  /* ── Step 4 · ready ─────────────────────────────────────────── */
  let avatarReady = false;
  function buildSummary() {
    const name = cleanName(nameInput.value);
    const b = selected || currentBuddy();
    const title = $('summaryTitle');
    const em = document.createElement('em');
    em.textContent = name + '.';
    title.replaceChildren('All set, ', em);   // textContent: names with symbols render as typed
    $('summarySubtitle').textContent =
      `${b.name} will be there when you start a session. Talk as much or as little as you like.`;
    $('summaryBuddy').textContent = b.name;
    $('summaryVibe').textContent = b.vibe;
    $('summaryHello').textContent = `"${buddyHello(b, name)}"`;
    document.documentElement.style.setProperty('--buddy', b.color);
    if (!avatarReady && typeof Avatar !== 'undefined') {
      Avatar.init('readyAvatar');
      avatarReady = true;
    }
    if (avatarReady) setTimeout(() => Avatar.setEmotion('happy', 0.7), 250);
  }

  $('btnLaunch').addEventListener('click', () => {
    if (!nameValid() || !selected) { show(!nameValid() ? 1 : 2); return; }
    stopCheck();
    localStorage.setItem('ee_user_name', cleanName(nameInput.value));
    saveBuddy(selected);
    localStorage.setItem('ee_onboarding_done', 'true');
    window.location.href = 'index.html';
  });

  // Enter on the welcome step starts; on the ready step launches.
  document.addEventListener('keydown', e => {
    if (e.key !== 'Enter' || e.target.closest('input, button, [role="radiogroup"]')) return;
    if (current === 0) show(1);
    else if (current === 4) $('btnLaunch').click();
  });
})();

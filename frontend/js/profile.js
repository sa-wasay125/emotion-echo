/**
 * EmotionEcho — profile page (Day 11).
 * Everything here comes from localStorage: the onboarding profile and the
 * session summaries app.js saves at each wrap-up (ee_session_history).
 */
(() => {
  if (!localStorage.getItem('ee_onboarding_done')) {
    window.location.href = 'onboarding.html';
    return;
  }

  const HISTORY_KEY = 'ee_session_history';
  const $ = id => document.getElementById(id);

  const JOURNEY = {
    improved: 'came out lighter',
    steady:   'a steady one',
    dipped:   'a hard one',
  };

  function loadHistory() {
    try {
      const list = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
      return Array.isArray(list) ? list.filter(e => e && typeof e === 'object') : [];
    } catch { return []; }
  }

  function fmtTotal(secs) {
    const m = Math.round(secs / 60);
    if (m < 1) return secs > 0 ? `${secs}s` : '0m';
    const h = Math.floor(m / 60);
    return h ? `${h}h ${m % 60}m` : `${m}m`;
  }
  function fmtShort(secs) {
    const m = Math.floor(secs / 60), s = secs % 60;
    return m ? `${m}m ${String(s).padStart(2, '0')}s` : `${s}s`;
  }
  const isEmotion = e => CONFIG.EMOTIONS.includes(e);

  /* ── Header ─────────────────────────────────────────────────── */
  function renderHeader() {
    const name = localStorage.getItem('ee_user_name') || 'You';
    const b = currentBuddy();
    $('heroName').textContent = name;
    const mono = $('heroMono');
    mono.textContent = name.trim().charAt(0).toUpperCase() || '?';
    mono.style.setProperty('--c', b.color);

    const line = $('heroLine');
    const strong = document.createElement('b');
    strong.textContent = b.name;
    strong.style.setProperty('--buddy-c', b.color);
    line.replaceChildren('You talk with ', strong, `, who's ${b.vibe}.`);
  }

  /* ── Stats + mood mix ───────────────────────────────────────── */
  function renderStats(history) {
    const sessions = history.length;
    const time = history.reduce((a, e) => a + (Number(e.duration_s) || 0), 0);
    const lighter = history.filter(e => e.journey === 'improved').length;

    const totals = {};
    history.forEach(e => {
      Object.entries(e.emotion_counts || {}).forEach(([emo, n]) => {
        if (isEmotion(emo)) totals[emo] = (totals[emo] || 0) + (Number(n) || 0);
      });
    });
    const reads = Object.values(totals).reduce((a, b) => a + b, 0);
    const ranked = Object.keys(totals).sort((a, b) => totals[b] - totals[a]);

    $('stSessions').textContent = sessions;
    $('stTime').textContent = fmtTotal(time);
    $('stLighter').textContent = sessions ? `${lighter} of ${sessions}` : '—';

    const mood = $('stMood');
    if (ranked.length) {
      const dot = document.createElement('span');
      dot.className = 'mood-dot';
      dot.dataset.e = ranked[0];
      const label = document.createElement('span');
      label.className = 'cap';
      label.textContent = ranked[0];
      mood.replaceChildren(dot, label);
    } else {
      mood.textContent = '—';
    }

    // Overall mood mix (only sessions that had camera reads contribute)
    $('mixSection').hidden = !reads;
    if (!reads) return;
    $('mixCaption').textContent = `${reads} mood read${reads === 1 ? '' : 's'}`;
    const bar = $('mixBar'), legend = $('mixLegend');
    bar.replaceChildren(); legend.replaceChildren();
    ranked.forEach(emo => {
      const pct = (totals[emo] / reads) * 100;
      const seg = document.createElement('span');
      seg.className = CONFIG.FILL_CLASS[emo] || '';
      seg.style.width = pct + '%';
      seg.title = `${emo} · ${Math.round(pct)}%`;
      bar.appendChild(seg);

      const item = document.createElement('span');
      const dot = document.createElement('i');
      dot.className = 'mood-dot';
      dot.dataset.e = emo;
      const n = document.createElement('b');
      n.textContent = Math.round(pct) + '%';
      item.append(dot, emo, n);
      legend.appendChild(item);
    });
  }

  /* ── Session list ───────────────────────────────────────────── */
  function moodBit(emo) {
    const frag = document.createDocumentFragment();
    const dot = document.createElement('span');
    dot.className = 'mood-dot';
    dot.dataset.e = isEmotion(emo) ? emo : 'neutral';
    const label = document.createElement('span');
    label.className = 'cap';
    label.textContent = isEmotion(emo) ? emo : 'no read';
    frag.append(dot, label);
    return frag;
  }

  function renderSessions(history) {
    const list = $('sessionList');
    list.replaceChildren();
    $('emptyState').hidden = history.length > 0;
    $('historyCaption').textContent = history.length ? `Last ${history.length} saved` : '';

    history.slice().reverse().forEach((e, i) => {
      const li = document.createElement('li');
      li.className = 'session';

      const row = document.createElement('button');
      row.type = 'button';
      row.className = 'session-row';
      row.setAttribute('aria-expanded', 'false');

      const when = document.createElement('div');
      when.className = 'when';
      const d = new Date(e.ended_at);
      const valid = !isNaN(d);
      const day = document.createElement('b');
      day.textContent = valid ? d.toLocaleDateString([], { weekday: 'short', day: 'numeric', month: 'short' }) : 'Earlier';
      const meta1 = document.createElement('span');
      meta1.textContent = [valid ? d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }) : '', e.buddy ? `with ${e.buddy}` : '']
        .filter(Boolean).join(' · ');
      when.append(day, meta1);

      const arc = document.createElement('div');
      arc.className = 'arc';
      if (e.start_mood || e.end_mood) {
        const to = document.createElement('span');
        to.className = 'to';
        to.textContent = '→';
        arc.append(moodBit(e.start_mood), to, moodBit(e.end_mood));
      } else {
        const none = document.createElement('span');
        none.className = 'to';
        none.textContent = 'Chat only, no mood reads';
        arc.append(none);
      }
      const j = document.createElement('span');
      j.className = 'journey ' + (JOURNEY[e.journey] ? e.journey : 'steady');
      j.textContent = JOURNEY[e.journey] || JOURNEY.steady;
      arc.append(j);

      const meta = document.createElement('div');
      meta.className = 'meta';
      const msgs = Number(e.messages) || 0;
      meta.textContent = `${fmtShort(Number(e.duration_s) || 0)} · ${msgs} message${msgs === 1 ? '' : 's'}`;

      const chev = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      chev.setAttribute('viewBox', '0 0 24 24');
      chev.setAttribute('class', 'chev');
      chev.innerHTML = '<path d="M6 9l6 6 6-6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>';

      row.append(when, arc, meta, chev);

      const note = document.createElement('div');
      note.className = 'session-note';
      note.id = 'note-' + i;
      row.setAttribute('aria-controls', note.id);
      const from = document.createElement('div');
      from.className = 'from';
      from.textContent = `A note from ${e.buddy || 'your buddy'}`;
      const p = document.createElement('p');
      p.textContent = e.closing_note || 'No note was saved for this session.';
      note.append(from, p);

      row.addEventListener('click', () => {
        const open = li.classList.toggle('open');
        row.setAttribute('aria-expanded', String(open));
      });

      li.append(row, note);
      list.appendChild(li);
    });
  }

  /* ── Settings ───────────────────────────────────────────────── */
  function flash(id) {
    const el = $(id);
    el.classList.add('show');
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.remove('show'), 1600);
  }

  // Name
  const nameInput = $('nameInput'), nameSave = $('nameSave');
  nameInput.value = localStorage.getItem('ee_user_name') || '';
  nameInput.addEventListener('input', () => {
    const v = nameInput.value.trim();
    nameSave.disabled = v.length < 2 || v === (localStorage.getItem('ee_user_name') || '');
  });
  $('nameForm').addEventListener('submit', ev => {
    ev.preventDefault();
    const v = nameInput.value.trim();
    if (v.length < 2) return;
    localStorage.setItem('ee_user_name', v);
    nameInput.value = v;
    nameSave.disabled = true;
    renderHeader();
    flash('nameSaved');
  });

  // Buddy
  function renderBuddies() {
    const grid = $('buddyGrid');
    const cur = currentBuddy();
    grid.replaceChildren();
    BUDDIES.forEach(b => {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = 'buddy' + (b.id === cur.id ? ' selected' : '');
      card.setAttribute('role', 'radio');
      card.setAttribute('aria-checked', String(b.id === cur.id));
      card.style.setProperty('--c', b.color);
      const mono = document.createElement('span');
      mono.className = 'monogram';
      mono.textContent = b.name[0];
      const nm = document.createElement('div');
      nm.textContent = b.name;
      const vibe = document.createElement('small');
      vibe.textContent = b.vibe;
      card.append(mono, nm, vibe);
      card.addEventListener('click', () => {
        if (b.id === currentBuddy().id) return;
        saveBuddy(b);
        renderBuddies();
        renderHeader();
        flash('buddySaved');
      });
      grid.appendChild(card);
    });
  }

  // Spoken replies (same key voice.js reads; default on)
  const sw = $('voiceSwitch');
  const ttsOk = 'speechSynthesis' in window;
  function renderVoice() {
    const on = ttsOk && localStorage.getItem('ee_voice_enabled') !== '0';
    sw.setAttribute('aria-checked', String(on));
    sw.disabled = !ttsOk;
    $('voiceHint').textContent = !ttsOk
      ? "This browser can't speak replies aloud."
      : on ? 'Your buddy reads replies aloud.' : 'Replies are text only.';
  }
  sw.addEventListener('click', () => {
    const on = sw.getAttribute('aria-checked') === 'true';
    localStorage.setItem('ee_voice_enabled', on ? '0' : '1');
    renderVoice();
  });

  // Data
  $('clearHistory').addEventListener('click', () => {
    const n = loadHistory().length;
    if (!n) return;
    if (!confirm(`Delete all ${n} saved session summar${n === 1 ? 'y' : 'ies'}? This can't be undone.`)) return;
    localStorage.removeItem(HISTORY_KEY);
    renderAll();
  });
  $('startOver').addEventListener('click', () => {
    if (!confirm("Clear your name, buddy, settings and session history? This can't be undone.")) return;
    Object.keys(localStorage)
      .filter(k => k.startsWith('ee_') && k !== 'ee_api_base')   // keep the dev backend override
      .forEach(k => localStorage.removeItem(k));
    window.location.href = 'onboarding.html';
  });

  function renderAll() {
    const history = loadHistory();
    renderHeader();
    renderStats(history);
    renderSessions(history);
  }

  renderAll();
  renderBuddies();
  renderVoice();
})();

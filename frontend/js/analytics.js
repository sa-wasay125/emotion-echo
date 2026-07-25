/**
 * EmotionEcho — Analytics Service
 * Tracks emotion history, session stats, and updates the right panel.
 */

const analytics = (() => {
  /* ── State ──────────────────────────────────────────────────── */
  const emotionCounts = {};
  CONFIG.EMOTIONS.forEach(e => (emotionCounts[e] = 0));

  let totalScans       = 0;
  let totalConfidence  = 0;
  let sessionStart     = null;
  let timerHandle      = null;
  const emotionHistory = [];   // [{emotion, confidence, ts}]

  /* ── DOM ─────────────────────────────────────────────────────── */
  const statMessages  = document.getElementById('statMessages');
  const statScans     = document.getElementById('statScans');
  const statDuration  = document.getElementById('statDuration');
  const statAvgConf   = document.getElementById('statAvgConf');
  const barChart      = document.getElementById('barChart');
  const trendIcon     = document.getElementById('trendIcon');
  const trendText     = document.getElementById('trendText');
  const dominantDisplay = document.getElementById('dominantDisplay');
  const historyPills  = document.getElementById('historyPills');

  /* ── Timer ───────────────────────────────────────────────────── */
  function startTimer() {
    sessionStart = Date.now();
    timerHandle = setInterval(updateDuration, 1000);
  }
  function stopTimer() {
    clearInterval(timerHandle);
    timerHandle = null;
  }
  function updateDuration() {
    if (!sessionStart) return;
    const secs = Math.floor((Date.now() - sessionStart) / 1000);
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    statDuration.textContent = `${m}:${s.toString().padStart(2, '0')}`;
  }

  /* ── Bar chart ───────────────────────────────────────────────── */
  function renderBarChart() {
    const max = Math.max(...Object.values(emotionCounts), 1);
    barChart.innerHTML = '';
    CONFIG.EMOTIONS.forEach(emotion => {
      const count = emotionCounts[emotion] || 0;
      const pct   = (count / max) * 100;
      const row = document.createElement('div');
      row.className = 'bar-row';
      row.innerHTML = `
        <span class="bar-label">${emotion}</span>
        <div class="bar-track">
          <div class="bar-fill ${CONFIG.FILL_CLASS[emotion]}" style="width:${pct}%"></div>
        </div>
        <span class="bar-count">${count}</span>
      `;
      barChart.appendChild(row);
    });
  }

  /* ── Trend (last 5 emotions) ─────────────────────────────────── */
  const VALENCE = {
    happy: 1, surprised: 0.5, neutral: 0,
    sad: -0.5, fearful: -0.5, disgust: -0.75, angry: -1,
  };

  function computeTrend() {
    if (emotionHistory.length < 3) return 'stable';
    const recent = emotionHistory.slice(-5);
    const older  = emotionHistory.slice(-10, -5);
    if (older.length === 0) return 'stable';

    const avg = arr => arr.reduce((s, e) => s + (VALENCE[e.emotion] ?? 0), 0) / arr.length;
    const diff = avg(recent) - avg(older);
    if (diff >  0.15) return 'improving';
    if (diff < -0.15) return 'worsening';
    return 'stable';
  }

  function renderTrend() {
    const trend = computeTrend();
    const map = {
      improving: { icon: '↗', text: 'Feeling better', cls: 'emo-happy' },
      worsening: { icon: '↘', text: 'Emotion dropping', cls: 'emo-sad' },
      stable:    { icon: '→', text: 'Holding steady', cls: 'emo-neutral' },
    };
    const t = map[trend] || map.stable;
    trendIcon.textContent = t.icon;
    trendIcon.className   = 'trend-icon ' + t.cls;
    trendText.textContent = t.text;
    return trend;
  }

  /* ── Dominant emotion ────────────────────────────────────────── */
  function renderDominant() {
    const dominant = Object.entries(emotionCounts)
      .sort((a, b) => b[1] - a[1])[0];
    if (dominant && dominant[1] > 0) {
      dominantDisplay.textContent = dominant[0];
      dominantDisplay.className = 'dominant-display ' + (CONFIG.EMOTION_CLASS[dominant[0]] || '');
    }
  }

  /* ── History pills ───────────────────────────────────────────── */
  function addHistoryPill(emotion) {
    // Keep max N pills
    if (historyPills.children.length >= CONFIG.HISTORY_MAX) {
      historyPills.removeChild(historyPills.firstChild);
    }
    const pill = document.createElement('div');
    pill.className = `history-pill ${CONFIG.EMOTION_CLASS[emotion] || ''}`;
    const glyph = CONFIG.EMOTION_GLYPHS[emotion] || '◌';
    pill.textContent = glyph;
    pill.title = emotion;
    historyPills.appendChild(pill);
  }

  /* ── Public API ──────────────────────────────────────────────── */
  return {
    startSession() { startTimer(); renderBarChart(); },
    stopSession()  { stopTimer(); },

    recordEmotionScan(emotion, confidence) {
      totalScans++;
      totalConfidence += confidence;

      if (emotionCounts[emotion] !== undefined) emotionCounts[emotion]++;
      else emotionCounts[emotion] = 1;

      emotionHistory.push({ emotion, confidence, ts: Date.now() });

      // Update stats
      statScans.textContent   = totalScans;
      statAvgConf.textContent = Math.round((totalConfidence / totalScans) * 100) + '%';

      // Re-render
      renderBarChart();
      const trend = renderTrend();
      renderDominant();
      addHistoryPill(emotion);

      return trend;
    },

    recordMessage() {
      const count = parseInt(statMessages.textContent) + 1;
      statMessages.textContent = count;
    },

    reset() {
      CONFIG.EMOTIONS.forEach(e => (emotionCounts[e] = 0));
      totalScans = 0; totalConfidence = 0;
      emotionHistory.length = 0;
      historyPills.innerHTML = '';
      statMessages.textContent = '0';
      statScans.textContent    = '0';
      statDuration.textContent = '0:00';
      statAvgConf.textContent  = '—';
      dominantDisplay.textContent = '—';
      dominantDisplay.className   = 'dominant-display';
      trendIcon.textContent = '◌';
      trendText.textContent = 'No data yet';
      renderBarChart();
    },
  };
})();

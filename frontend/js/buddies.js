/**
 * EmotionEcho — the buddies a user can talk to.
 * Shared by onboarding, the call screen and the profile page.
 * `emoji` is still written to localStorage for older pages; the UI uses monograms.
 */
const BUDDIES = [
  { id: 'max', emoji: '😎', name: 'Max', vibe: 'chill & real',    color: '#d9875c',
    hello: "Hey {name}. No script, no pressure. What's actually going on with you?" },
  { id: 'sam', emoji: '🤝', name: 'Sam', vibe: 'warm & steady',   color: '#c9a46a',
    hello: "Hi {name}, I'm glad you're here. Take your time. How are you really doing?" },
  { id: 'leo', emoji: '🔥', name: 'Leo', vibe: 'bold & honest',   color: '#cf6b55',
    hello: "{name}. Straight up: how's today treating you? I can take the real answer." },
  { id: 'mia', emoji: '💙', name: 'Mia', vibe: 'calm & gentle',   color: '#7fa3c7',
    hello: "Hi {name}. Let's slow down for a second. How are you feeling right now?" },
  { id: 'jay', emoji: '⚡', name: 'Jay', vibe: 'energetic & fun', color: '#d9b44a',
    hello: "Hey hey, {name}! Tell me one thing about your day, good or bad." },
  { id: 'ava', emoji: '🌿', name: 'Ava', vibe: 'wise & caring',   color: '#8fae7e',
    hello: "Hello, {name}. Whatever today has been, there's room for it here. Where would you like to start?" },
];

/** A buddy's opening line, addressed to the user. */
function buddyHello(b, name) {
  return b.hello.replace('{name}', name || 'there');
}

/** The buddy saved in localStorage, falling back to Sam. */
function currentBuddy() {
  const id = localStorage.getItem('ee_avatar_id');
  return BUDDIES.find(b => b.id === id) || BUDDIES[1];
}

/** Save a buddy choice (same keys onboarding has always written). */
function saveBuddy(b) {
  localStorage.setItem('ee_avatar_id', b.id);
  localStorage.setItem('ee_avatar_emoji', b.emoji);
  localStorage.setItem('ee_avatar_name', b.name);
  localStorage.setItem('ee_avatar_vibe', b.vibe);
}

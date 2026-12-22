/**
 * EmotionEcho — the buddies a user can talk to.
 * Shared by onboarding, the call screen and the profile page.
 * `emoji` is still written to localStorage for older pages; the UI uses monograms.
 */
const BUDDIES = [
  { id: 'sam', emoji: '🤝', name: 'Sam', vibe: 'warm & steady',   color: '#c9a46a',
    hello: "Hi {name}, I'm glad you're here. Take your time. How are you really doing?" },
  { id: 'leo', emoji: '🔥', name: 'Leo', vibe: 'bold & honest',   color: '#cf6b55',
    hello: "{name}. Straight up: how's today treating you? I can take the real answer." },
  { id: 'mia', emoji: '💙', name: 'Mia', vibe: 'calm & gentle',   color: '#7fa3c7',
    hello: "Hi {name}. Let's slow down for a second. How are you feeling right now?" },
];

/** A buddy's opening line, addressed to the user. */
function buddyHello(b, name) {
  return b.hello.replace('{name}', name || 'there');
}

const DEFAULT_BUDDY = BUDDIES.find(b => b.id === 'sam');

// There used to be six; anyone who had picked one of the others gets the closest match.
const RETIRED = { max: 'sam', jay: 'leo', ava: 'mia' };

/** The buddy saved in localStorage, falling back to Sam. */
function currentBuddy() {
  const id = localStorage.getItem('ee_avatar_id');
  return BUDDIES.find(b => b.id === id) || DEFAULT_BUDDY;
}

/** Save a buddy choice (same keys onboarding has always written). */
function saveBuddy(b) {
  localStorage.setItem('ee_avatar_id', b.id);
  localStorage.setItem('ee_avatar_emoji', b.emoji);
  localStorage.setItem('ee_avatar_name', b.name);
  localStorage.setItem('ee_avatar_vibe', b.vibe);
}

{
  const moved = RETIRED[localStorage.getItem('ee_avatar_id')];
  if (moved) saveBuddy(BUDDIES.find(b => b.id === moved));
}

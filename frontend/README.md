# EmotionEcho — Frontend

Plain HTML, CSS and JavaScript. **No build step and no npm:** serve the folder and open it.

## Pages

| Page | What it is |
| :-- | :-- |
| `onboarding.html` | First run, five steps: welcome, your name, your buddy (with how they'd say hi), a camera and mic check, and a ready screen |
| `index.html` | The call screen: your camera tile, your buddy's tile, the control dock, the chat drawer and the session wrap-up card |
| `profile.html` | Your stats, overall mood mix, session history and settings (name, buddy, spoken replies, clearing data) |

## Structure

```
frontend/
├── onboarding.html
├── index.html
├── profile.html
├── css/
│   └── theme.css       design tokens, fonts, shared components
└── js/
    ├── config.js       API base URL, endpoints, emotion list
    ├── buddies.js      the six buddies (name, vibe, colour), shared by every page
    ├── session.js      session ID
    ├── avatar.js       the buddy's animated SVG face
    ├── voice.js        spoken replies (Web Speech API) + lip-sync hooks
    ├── emotion.js      camera/mic capture, /emotion/realtime every 10s
    ├── chat.js         /chat/message, message bubbles, choice chips
    ├── app.js          call screen: wires everything together, wrap-up
    ├── onboarding.js   onboarding steps, camera/mic check, history-aware back
    └── profile.js      profile page
```

Page-specific styles live in a `<style>` block in each HTML file; shared tokens and components are in `css/theme.css`.

## Run it

```bash
# from the frontend/ folder
python -m http.server 5500
```

Open http://localhost:5500. The backend's default CORS settings already allow this origin.

The frontend talks to `http://localhost:8000` by default. To point it at a backend on another port, run this in the browser console:

```js
localStorage.setItem('ee_api_base', 'http://localhost:8010')
```

## What's stored in the browser

Everything below lives in `localStorage` and never leaves the browser, except the name and buddy, which are sent along with chat messages so the buddy can use them.

| Key | Holds |
| :-- | :-- |
| `ee_onboarding_done` | onboarding finished |
| `ee_user_name` | your name |
| `ee_avatar_id`, `ee_avatar_name`, `ee_avatar_vibe`, `ee_avatar_emoji` | your buddy |
| `ee_voice_enabled` | spoken replies on (`1`) or off (`0`) |
| `ee_session_history` | the last 30 session summaries, saved at each wrap-up |
| `ee_api_base` | optional backend URL override (dev) |

## Screen sizes

Every page works from 320px phones up. On the call screen:

- **Desktop:** your tile, your buddy's tile, and the chat as a third column.
- **Tablets / small laptops (≤1000px):** the chat floats over your tile.
- **Phones (≤760px):** your buddy fills the screen and your camera becomes a picture-in-picture; the chat and the wrap-up open as full-screen sheets.
- **Phones in landscape:** compact top bar and dock, tiles side by side.

Safe areas (notches, home indicator) are respected, and text inputs are 16px on phones so iOS doesn't zoom in.

## Caching

Script and stylesheet tags carry a `?v=` version. Bump it after editing a file, or browsers may keep running the old copy.

## Browser support

A current Chrome, Edge, Firefox or Safari. Camera and mic need `localhost` or HTTPS. Spoken replies use the browser's built-in speech; in a browser without it, the voice button is disabled.

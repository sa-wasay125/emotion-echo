# EmotionEcho — Frontend

Vanilla HTML/CSS/JS frontend for the EmotionEcho multimodal emotion detection app.  
**No build step. No npm. Drop in and serve.**

---

## Structure

```
frontend/
├── index.html          # Entry point
├── css/
│   └── main.css        # All styles (tokens, layout, components)
└── js/
    ├── config.js       # API base URL + constants
    ├── session.js      # Session ID management
    ├── emotion.js      # Camera capture + /emotion/realtime polling
    ├── chat.js         # /chat/message + message rendering
    ├── analytics.js    # Emotion history, stats, bar chart
    ├── ui.js           # Toast, status bar, emotion card, ambience
    └── app.js          # Orchestrator — wires everything together
```

---

## Quick Start

### 1. Configure backend URL

Edit `js/config.js`:
```js
API_BASE: 'http://localhost:8000',  // ← change for production
```

### 2. Serve the frontend

Use any static file server. Examples:

```bash
# Python (from the frontend/ directory)
python -m http.server 5173

# Node.js (npx, no install needed)
npx serve .

# VS Code: Live Server extension → right-click index.html → Open with Live Server
```

Then open `http://localhost:5173` in your browser.

### 3. Start the backend

```bash
cd backend
uvicorn main:app --reload --port 8000
```

Make sure CORS allows `http://localhost:5173` (already in `backend/config.py`).

---

## Features

| Feature | Description |
|---|---|
| **Webcam Capture** | Mirrors the video feed; captures a JPEG every N seconds |
| **Audio (optional)** | Toggle to record a 3-second audio clip alongside face |
| **Realtime Detection** | Polls `/emotion/realtime` — face required, audio optional |
| **Emotion Card** | Animated glyph, name, confidence bar per emotion |
| **Ambient Background** | Background orbs shift colour with detected emotion |
| **Empathetic Chat** | Full conversation via `/chat/message` with Gemini agent |
| **Emotion Ribbon** | Shows current emotion + trend above the chat |
| **Analytics Panel** | Bar chart of emotion frequency, trend, dominant emotion |
| **Session Stats** | Message count, scan count, duration, average confidence |
| **Keyboard Shortcut** | `Ctrl/Cmd + Enter` to toggle session |

---

## Emotion Labels

The fusion model outputs 7 emotions:  
`angry · disgust · fearful · happy · neutral · sad · surprised`

---

## Production Deployment

For production (e.g. Vercel/Netlify static hosting):

1. Update `CONFIG.API_BASE` in `js/config.js` to your hosted backend URL
2. Ensure the backend `CORS_ORIGINS` includes your frontend domain
3. Deploy the `frontend/` folder as a static site

---

## Browser Requirements

- Chrome / Edge 89+ (WebRTC + MediaRecorder)
- Firefox 86+ 
- Safari 15.4+ (limited MediaRecorder support — audio may not work on Safari)
- HTTPS required in production for camera access

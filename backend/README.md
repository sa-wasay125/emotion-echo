# EmotionEcho — Backend

FastAPI service that reads a user's mood from a camera frame (and optionally a short voice clip), keeps per-session mood state, and generates the buddy's replies with Google Gemini.

## What it does

- **Mood reads:** runs the face model (ViT, FER2013) and the voice model (CNN on log-mel spectrograms, RAVDESS), then blends them with weighted late fusion (0.75 face, 0.25 voice).
- **Session state:** smooths the last three reads, ignores reads under 40% confidence, tracks whether the user hit a low point and whether they've recovered (the one-time "feeling better" moment).
- **Conversation:** builds a prompt from the user's message, their current mood and trend, the buddy's personality and the recent conversation, then calls Gemini.
- **Wrap-up:** summarizes the session and asks Gemini for a short closing note, falling back to a template if Gemini is unavailable.

Sessions live in memory and expire after an hour of inactivity. Uploaded frames and clips are written to a temporary file for inference and deleted straight after.

## Setup

From the **project root** (not `backend/`), in the conda env `ee`:

```bash
pip install -r ml/requirements.txt -r backend/requirements.txt
```

Create `backend/.env`:

```ini
GEMINI_API_KEY=your-key-here
```

The model weights aren't in the repository. Put them at:

```
ml/models/face_model/best_model.pth
ml/models/audio_model/best_model.pth
ml/models/fusion_model/best_model.pth   # optional; only used with fusion_strategy='mlp'
```

## Run

```bash
python -m backend.main
```

It serves on port 8000. Set `PORT` to change it (for example `PORT=8010`). Interactive API docs are at `/docs`.

Run it as a module from the project root: the code imports `backend.*` and loads `backend/.env` from there, so `uvicorn main:app` inside `backend/` won't work.

## Tests

```bash
python -m pytest tests -q
```

From the project root. The real models load, but Gemini is replaced with a fake, so the tests are free, offline and repeatable. They cover health, chat (validation, errors, the opening line, the feeling-better milestone), mood reads, wrap-up and the Gemini timeout.

## Settings

All optional except the API key. Set them in `backend/.env`.

| Setting | Default | What it does |
| :-- | :-- | :-- |
| `GEMINI_API_KEY` | — | Gemini API key (`GOOGLE_API_KEY` also works) |
| `AGENT_MODEL` | `gemini-2.5-flash` | Model to try first; others are tried if it's over quota |
| `AGENT_MAX_TOKENS` | `1024` | Max reply length |
| `AGENT_TEMPERATURE` | `0.82` | Reply variety |
| `SESSION_TIMEOUT` | `3600` | Seconds of inactivity before a session is dropped |
| `ML_PATH` | `ml` | Path to the `ml/` folder |
| `FACE_MODEL`, `AUDIO_MODEL`, `FUSION_MODEL` | `models/.../best_model.pth` | Weight paths, relative to `ML_PATH` |
| `DEBUG` | `true` | Debug logging, auto-reload, and error details in 500 responses |
| `CORS_ORIGINS` | localhost dev ports incl. `:5500` | Allowed frontend origins (a JSON list) |

## Endpoints

### `GET /health`

```json
{ "status": "healthy", "app_name": "EmotionEcho", "version": "1.0.0",
  "ml_models_loaded": true, "agent_available": true, "timestamp": "..." }
```

### `POST /emotion/realtime`

Multipart form: `session_id`, `face_image` (JPEG), optional `audio_file` (WAV).

```json
{ "emotion": "sad", "confidence": 0.62,
  "raw_emotion": "sad", "raw_confidence": 0.58,
  "counted": true, "mode": "fusion",
  "face_emotion": "sad", "audio_emotion": "neutral",
  "latency_ms": 184.2, "feeling_better": false }
```

`emotion` / `confidence` are the session-smoothed values. `counted` is false when the read was too uncertain to keep. If no face is in the frame, the response is `{ "emotion": null, "no_face": true, "counted": false, ... }` and nothing is stored.

### `POST /emotion/detect`

One-off detection with no session: multipart `face_image` and/or `audio_file`. Returns the fusion result (emotion, confidence, per-emotion probabilities, mode).

### `POST /chat/message`

```json
{ "session_id": "...", "user_message": "work has been a lot lately",
  "buddy_name": "Mia", "buddy_vibe": "calm & gentle", "user_name": "Alex",
  "opening_line": "Hi Alex. Let's slow down for a second. How are you feeling right now?" }
```

`opening_line` is the buddy's on-screen greeting. Send it with the first message of a session; it's added to the history (once) so the reply follows on from it.

```json
{ "reply": "...",
  "emotion_context": { "current": "sad", "previous": "neutral", "trend": "worsening" },
  "feeling_better": false }
```

`emotion_context.current` and `trend` are `null` until the session has a mood read. `feeling_better` is true on the one reply where the buddy acknowledges the user feeling better. Returns `429` with a `Retry-After` header when every Gemini model is over quota.

### `POST /chat/wrapup`

```json
{ "session_id": "...", "buddy_name": "Mia", "buddy_vibe": "calm & gentle",
  "user_name": "Alex", "duration_s": 412 }
```

```json
{ "summary": { "duration_s": 412, "scans": 38, "messages": 6,
               "emotion_counts": { "neutral": 14, "sad": 11, "happy": 9 },
               "dominant": "neutral", "start_mood": "sad", "end_mood": "happy",
               "valence_shift": 0.61, "journey": "improved",
               "had_low": true, "feeling_better": true },
  "closing_note": "...", "note_source": "agent" }
```

`journey` is `improved`, `steady` or `dipped`. `note_source` is `agent` or `fallback`. For an unknown session, `summary` and `closing_note` are `null`.

## Errors

Every error comes back as `{"detail": "..."}` with a sentence the frontend can show as is.

| Status | When |
|---|---|
| 400 | Empty chat message, or an empty camera frame |
| 413 | Camera frame over 5 MB (audio clips over 10 MB are ignored, and the face is read alone) |
| 422 | Chat message over 2000 characters, or other invalid fields |
| 429 | Gemini rate limit hit on every model; `Retry-After` header when Gemini gives one |
| 502 | Gemini failed or returned no usable reply |
| 503 | Mood models still loading, or no Gemini key configured |

A frame with no readable face (including an unreadable image) is not an error: it returns `no_face: true` and isn't counted as a mood read. Logs record the error type and message, not the user's conversation.

## Layout

```
backend/
├── main.py                  app, CORS, /health, startup
├── config.py                settings from backend/.env
├── api/
│   ├── emotion.py           /emotion/realtime, /emotion/detect
│   └── chat.py              /chat/message, /chat/wrapup (+ request models)
├── services/
│   ├── ml_service.py        loads the models once, runs inference
│   ├── session_service.py   per-session mood state, smoothing, milestones, summary
│   └── agent_service.py     Gemini prompts, model fallback, wrap-up note
└── models/schemas.py        response model for /health
```

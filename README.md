<div align="center">

<br/>

# EmotionEcho

**A companion that notices how you're feeling, not just what you type.**

EmotionEcho reads your facial expression and the tone of your voice while you talk,<br/>
and a buddy adjusts to how you're doing until you feel a little better.<br/>
Type to them, or talk out loud like a video call.

<br/>

### [▶ Try it live: emotion-echo-ten.vercel.app](https://emotion-echo-ten.vercel.app)

<sub>Free, no sign-up. Works best in Chrome or Edge. The first visit downloads the mood models (about 180 MB) once; after that they load from your browser's cache.</sub>

<br/>

[**How it works**](#how-it-works) &nbsp;·&nbsp;
[**Two ways to talk**](#two-ways-to-talk) &nbsp;·&nbsp;
[**Deploying**](#deploying) &nbsp;·&nbsp;
[**Getting started**](#getting-started) &nbsp;·&nbsp;
[**API**](#api) &nbsp;·&nbsp;
[**Roadmap**](#roadmap)

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-1d1a16?style=flat-square&logo=python&logoColor=efe6d6&labelColor=12100d)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-1d1a16?style=flat-square&logo=fastapi&logoColor=efe6d6&labelColor=12100d)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-1d1a16?style=flat-square&logo=pytorch&logoColor=efe6d6&labelColor=12100d)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX_Runtime-Web-1d1a16?style=flat-square&logo=onnx&logoColor=efe6d6&labelColor=12100d)
![Gemini](https://img.shields.io/badge/Gemini-2.5_Flash-1d1a16?style=flat-square&logo=googlegemini&logoColor=efe6d6&labelColor=12100d)
![Vanilla JS](https://img.shields.io/badge/Frontend-vanilla_JS-1d1a16?style=flat-square&logo=javascript&logoColor=efe6d6&labelColor=12100d)
![License](https://img.shields.io/badge/License-MIT-d9875c?style=flat-square&labelColor=12100d)

<br/>

<img src="docs/assets/app-chat.png" alt="EmotionEcho call screen: your tile, your buddy's tile, and the conversation drawer" width="100%"/>

<sub>A session in chat-only mode. With the camera on, the left tile shows your video and a live mood chip.</sub>

</div>

<br/>

## Highlights

<table>
  <tr>
    <td width="33%" valign="top">
      <h3>Reads the room</h3>
      A Vision Transformer reads your face and a CNN listens to the tone of your voice, every 10 seconds, right in your browser.
    </td>
    <td width="33%" valign="top">
      <h3>Talks like a call</h3>
      Hands-free: just talk, pause, and your buddy answers out loud with a lip-synced face. Or just type, if you'd rather.
    </td>
    <td width="33%" valign="top">
      <h3>Notices when you lift</h3>
      Once you've been low and start feeling better, your buddy picks up on it and offers to keep going or wrap up.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <h3>Three buddies</h3>
      Sam, Leo and Mia, each with their own voice, way of talking and greeting.
    </td>
    <td valign="top">
      <h3>Honest about doubt</h3>
      No face in view means no guess. Weak reads are dropped, and the mood shown is smoothed over the last three.
    </td>
    <td valign="top">
      <h3>Stays on your device</h3>
      The mood models run in your browser, so your camera never leaves it. In a call, what you say goes to Gemini so your buddy can answer.
    </td>
  </tr>
</table>

<br/>

## How it works

Every 10 seconds during a session, the browser reads one camera frame (and, on a call, the tone of what you just said) with two models running on your own device, fuses the readings into a single mood, and sends only that result (a label and a confidence) to the server. The server tracks how your mood moves over the session and passes it along with your message to the conversational agent.

The models were trained in PyTorch and exported to ONNX (`ml/export_onnx.py`) to run in the browser with ONNX Runtime Web. The face model keeps its weights in 16-bit floats to halve the download (172 MB, once, then cached) while computing in full precision. On test images and clips both give the same answer as the PyTorch originals (largest probability difference 0.0007). Face detection uses the same OpenCV Haar cascade, in OpenCV.js, so a frame is cropped exactly as it was in training.

| Signal | Model | Trained on | Output |
| :-- | :-- | :-- | :-- |
| **Face** | Vision Transformer (`google/vit-base-patch16-224`), fine-tuned | FER2013 | 7 emotions |
| **Voice** | Compact CNN on log-mel spectrograms | RAVDESS | 8 emotions, mapped onto the face labels |
| **Fusion** | Weighted late fusion: 0.85 face, 0.15 voice | — | one mood with a confidence |
| **Conversation** | Gemini (`gemini-2.5-flash`, with fallbacks) | — | a reply in your buddy's style |
| **Speech** | Murf (`falcon-2.1`), one voice per buddy | — | the reply, spoken aloud |

The pipeline is deliberately cautious, because a wrong read is worse than no read:

- **No face, no guess.** If no face is found in the frame, the read is skipped and the mood chip says so, rather than showing a stale or invented emotion. The voice alone never decides your mood: it may be someone else talking in the room.
- **Face leads, voice nudges.** The voice model only gets 15% of the say, so it can tip a close call but never override a clear face read.
- **Silence gate.** Near-silent mic clips are ignored instead of being classified as an emotion.
- **Same steps everywhere.** The browser repeats the Python preprocessing step for step (even Pillow's resizing), so a reading in your browser matches the server's.
- **Matched preprocessing.** Frames are converted to grayscale and cropped to the face so they look like the FER2013 images the model learned from.
- **Smoothing.** The mood shown is a confidence-weighted blend of the last three reads, and anything below 40% confidence isn't counted.
- **Words count too.** If you *say* you're struggling or feeling better, that is taken into account alongside what the sensors report.

<br/>

## Two ways to talk

When you start a session you pick **Call** or **Chat**. Your last choice is marked, and the two stay separate: a call has no typing box (the conversation drawer is its transcript), and a chat never uses the mic.

| | **Chat** | **Call** |
| :-- | :-- | :-- |
| **You** | type | just talk; pause and your buddy answers. Tapping the status chip (or <kbd>Space</kbd>) sends right away |
| **Your buddy** | replies in the chat (and can read it aloud) | answers out loud, with the words on screen |
| **Interrupting** | — | tap the chip while your buddy is talking and they stop to listen |
| **Best for** | quiet places, or when others are around | headphones, or a quiet room |

**How call mode hears you.** The mic and your buddy's voice take turns, like a walkie-talkie: the mic opens when it's your turn and closes the moment you pause, before your buddy speaks. So your buddy never hears itself, and on a phone with Bluetooth headphones its voice isn't cut off (while a page holds the mic, Android switches the headset into phone-call mode, where the phone's speech voice can't be heard). Gemini writes down what you said, word for word, in whatever language you speak, and is told to keep only the person talking into the mic, not the TV or people nearby. The tone of your voice from that turn feeds the next mood reading.

**Every buddy has their own voice.** Replies are spoken by [Murf](https://murf.ai/api), a different voice for each buddy (`backend/api/speech.py`). The server asks for the audio, so the key never reaches the browser. If Murf is slow, down or not set up, the device's own voice says the line instead.

**On phones.** Speech is unlocked by your tap on Call or Chat (phones only let a page talk after a tap), the screen stays awake during a session, and if the phone never reports that speech finished, a timer moves the call on.

**When Gemini is busy.** If the main model is slow to answer, a backup model is asked at the same time and the first answer wins, so one stalled model doesn't stall your call. A normal turn takes about 3 seconds from when you finish to your buddy answering.

<br/>

## What a session feels like

1. **Pick a buddy.** Three buddies: Sam (warm and steady), Leo (bold and honest) and Mia (calm and gentle), each with their own voice. Setup also checks your camera and mic up front, and lets you choose which ones to use. Virtual devices (OBS, Iriun, VB-Audio) are skipped by default, so you get your real camera and mic.
2. **Start a session.** Your buddy says hello. With camera access you get live mood reads; without it, the session falls back to chat only.
3. **Talk.** Type, or switch to call mode and talk out loud. Replies are shaped by your mood and how it is trending, and are spoken aloud with lip-synced animation.
4. **Feeling better.** Once you've been low during a session and then lift (by the sensors or in your own words), your buddy notices once and asks if you'd like to keep going or wrap up.
5. **Wrap up.** You get a short summary of the session: where you started and ended, how your mood was spread over the session, and a closing note from your buddy.
6. **Look back.** Your profile page collects your last 30 sessions with their notes, your overall mood mix and how often you left feeling lighter. You can change your name, buddy and voice settings there too. All of it is stored in your browser.

<table>
  <tr>
    <td width="50%"><img src="docs/assets/onboarding.png" alt="Onboarding welcome screen"/></td>
    <td width="50%"><img src="docs/assets/app-wrapup.png" alt="Session wrap-up card"/></td>
  </tr>
  <tr>
    <td align="center"><sub>Onboarding</sub></td>
    <td align="center"><sub>Session wrap-up (sample data)</sub></td>
  </tr>
</table>

<br/>

## Architecture

```mermaid
flowchart LR
    subgraph Browser["Your browser · vanilla JS"]
        CAM["Camera frame<br/>every 10s"]
        subgraph ML["Mood models · ONNX Runtime Web"]
            FACE["Face<br/>ViT · FER2013"]
            AUD["Voice<br/>CNN on mel · RAVDESS"]
            FUSE{"Weighted fusion<br/>0.85 / 0.15"}
        end
        STATE[("Session state<br/>held by the browser")]
        UI["Call screen<br/>avatar · chat · wrap-up"]
        TALK["Hands-free talk<br/>(call mode)"]
    end

    HUB[("Model files<br/>Hugging Face Hub")]

    subgraph API["API · FastAPI on Vercel"]
        RD["/emotion/reading<br/>smoothing · low point<br/>feeling-better"]
        CHAT["/chat/message"]
        VOICE["/chat/voice"]
        WRAP["/chat/wrapup"]
    end

    LLM["Gemini agent"]

    HUB -. first visit, then cached .-> ML
    CAM --> FACE --> FUSE
    TALK --> AUD --> FUSE
    FUSE -- mood only --> RD
    STATE <--> RD
    STATE <--> CHAT
    UI -- message --> CHAT
    TALK -- recording --> VOICE
    VOICE -- transcribe --> LLM
    VOICE -- your words --> CHAT
    CHAT --> LLM
    WRAP --> LLM
    LLM -- reply --> UI
```

The API keeps nothing between requests, so it can run as serverless functions: the browser holds the session's state (recent moods, the conversation, milestones), sends it with each call and keeps the updated copy that comes back. The server checks everything it receives, so a tampered state can't inject anything.

<br/>

## Deploying

The live app runs on free tiers: the site and API on **Vercel** (`vercel.json`, entry point `api/index.py`, with only the light Python dependencies in the root `requirements.txt`), and the model files on the **Hugging Face Hub** ([sa-wasay/emotion-echo-models](https://huggingface.co/sa-wasay/emotion-echo-models)). Set `GEMINI_API_KEY` (and `MURF_API_KEY` for the buddies' voices) in the Vercel project's environment variables and deploy with `vercel deploy --prod`.

To rebuild the browser models after retraining: `python ml/export_onnx.py` (writes `ml/onnx/` and checks each export against PyTorch), then upload `face.f16w.onnx` and `audio.onnx` to the model repo. For local development, copy them into `frontend/models/`.

<br/>

## Getting started

### Prerequisites

- Python 3.10+ (developed in a conda env named `ee`)
- A [Gemini API key](https://aistudio.google.com/apikey)
- Trained model weights. **They aren't in this repository.** Put them at:

  ```
  ml/models/face_model/best_model.pth
  ml/models/audio_model/best_model.pth
  ```

  You can also train your own with the scripts in `ml/training/` (FER2013 for face, RAVDESS for voice).

### 1 · Install

```bash
conda create -n ee python=3.10 -y
conda activate ee
pip install -r ml/requirements.txt -r backend/requirements.txt
```

### 2 · Configure

Create `backend/.env`:

```ini
GEMINI_API_KEY=your-key-here
MURF_API_KEY=your-murf-key      # optional: the buddies' real voices
```

The frontend's origin (`http://localhost:5500`) is already allowed by the default CORS settings in `backend/config.py`.

### 3 · Run

```bash
# backend (from the project root)
python -m backend.main            # serves on :8000; set PORT to change it

# frontend, in a second terminal
cd frontend
python -m http.server 5500
```

Open **http://localhost:5500**. Onboarding runs the first time. On localhost the mood models load from `frontend/models/` (run `python ml/export_onnx.py` and copy `ml/onnx/face.f16w.onnx` and `ml/onnx/audio.onnx` there), and the face detector file is already in that folder.

> If you run the backend on a port other than 8000, point the frontend at it from the browser console:
> `localStorage.setItem('ee_api_base', 'http://localhost:8010')`

<br/>

## API

| Method | Endpoint | What it does |
| :-- | :-- | :-- |
| `GET` | `/health` | Liveness check, with whether the agent is ready |
| `POST` | `/emotion/reading` | A mood read in the browser + session state → smoothed mood, updated state, feeling-better signal |
| `POST` | `/emotion/realtime` | Local backend only: one frame (+ optional audio clip) read by the server's models |
| `POST` | `/emotion/detect` | Local backend only: one-off emotion detection without session state |
| `POST` | `/chat/message` | Your message + session mood → buddy's reply, with the feeling-better signal |
| `POST` | `/chat/voice` | Call mode: one spoken turn (WAV) → what you said + buddy's reply |
| `POST` | `/chat/speak` | A buddy + a line → the line as MP3 in that buddy's voice |
| `POST` | `/chat/wrapup` | Ends a session → summary (start/end mood, mix, counts) and a closing note |

Every session call takes the session's `state` and returns it updated. On the live site the API is served under `/api`.

Interactive docs are served at `/docs` while the local backend is running.

<br/>

## Project structure

```
emotion-echo/
├── api/index.py                live API on Vercel (chat + session routes, no ML)
├── backend/
│   ├── main.py                 FastAPI app, CORS, health
│   ├── config.py               settings from .env
│   ├── api/                    emotion, reading + chat routes
│   ├── services/
│   │   ├── ml_service.py       loads the PyTorch models (local backend)
│   │   ├── session_service.py  smoothing, low point, feeling-better, summary, state
│   │   └── agent_service.py    Gemini prompts, buddies, transcription, model failover
│   └── models/schemas.py       response models
├── ml/
│   ├── models/                 face (ViT), audio (CNN), fusion definitions
│   ├── preprocessing/          face crop + grayscale, mel spectrograms
│   ├── training/               training scripts
│   ├── predict_*.py            inference entry points
│   └── export_onnx.py          exports both models for the browser, checked against PyTorch
└── frontend/
    ├── onboarding.html         name + buddy picker
    ├── index.html              call screen
    ├── profile.html            stats, session history, settings
    ├── css/theme.css           design tokens
    ├── models/                 face detector (+ local model copies)
    └── js/                     mood models (mood-model.js), camera, voice, call mode, avatar, chat
tests/                          backend tests (pytest)
```

Run the tests with `python -m pytest tests -q` from the project root (with `PYTHONPATH=.`).

<br/>

## Roadmap

EmotionEcho is being built as an 18-day project.

- [x] **Days 1–5:** face and voice models, fusion, FastAPI backend, Gemini agent, call screen
- [x] **Day 6:** spoken replies with lip-synced avatar
- [x] **Days 7–8:** expressive avatar, face preprocessing fixes
- [x] **Day 9:** silence gate for audio
- [x] **Day 10:** feeling-better milestone and session wrap-up
- [x] **Audit:** sensing accuracy, fusion weighting and flow fixes, plus a full UI redesign
- [x] **Day 11:** profile page with session history, stats and settings
- [x] **Day 12:** onboarding polish: camera/mic check, buddy greetings, keyboard and back-button support
- [x] **Day 13:** works on phones and tablets (picture-in-picture camera, full-screen chat, safe areas)
- [x] **Day 14:** error handling: clear messages for every failure, retry for failed messages, recovers from dropped connections and a sleeping server
- [x] **Day 15:** performance: mood reads no longer wait behind chat replies, faster cold starts, warmed-up models, no scans in background tabs
- [x] **Day 16:** quality audit: 22 backend tests, accessibility (WCAG AA contrast, keyboard, screen readers), Gemini timeout, edge cases
- [x] **Live testing:** real camera and mic in Chrome; picks real devices over virtual ones; steadier mood reads
- [x] **Call mode:** talk out loud with tap-to-talk, Gemini transcription, backup models when Gemini is busy (28 backend tests)
- [x] **Day 17:** deployed for free: mood models run in the browser (ONNX), API on Vercel, model files on the Hugging Face Hub (34 backend tests)
- [x] **Day 18:** launched: live checks on desktop, phone and tablet layouts and a full call with Leo; fixed the mic opening twice at the start of a call

<br/>

## Use it responsibly

EmotionEcho is a companion, **not a medical device and not a therapist.** Reading emotions from faces and voices is imperfect. It varies with lighting, camera angle, accent and culture, and the models here can and will be wrong. Nothing it says is a diagnosis.

Your mood is read on your own device: camera frames and mood-sensing audio never leave your browser, and only the resulting mood (a label and a confidence) is sent to the server. Your messages, and in call mode your recorded turns, are sent to Google's Gemini API to transcribe them and generate replies. When replies are spoken aloud, their text is sent to Murf to make the audio. EmotionEcho itself stores nothing on the server between requests.

**If you're in crisis or thinking about harming yourself, please reach out to someone now.** In the US, call or text **988**. In the UK and Ireland, call Samaritans at **116 123**. Elsewhere, [findahelpline.com](https://findahelpline.com) lists free, confidential services in your country.

<br/>

<div align="center">
<sub>MIT License · © 2025 sa-wasay125</sub>
</div>

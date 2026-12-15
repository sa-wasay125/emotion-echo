<div align="center">

<br/>

# EmotionEcho

**A companion that notices how you're feeling, not just what you type.**

EmotionEcho reads your facial expression and the tone of your voice while you talk,<br/>
and a conversational buddy adjusts to how you're doing until you feel a little better.

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-1d1a16?style=flat-square&logo=python&logoColor=efe6d6&labelColor=12100d)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-1d1a16?style=flat-square&logo=fastapi&logoColor=efe6d6&labelColor=12100d)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-1d1a16?style=flat-square&logo=pytorch&logoColor=efe6d6&labelColor=12100d)
![Gemini](https://img.shields.io/badge/Gemini-2.5_Flash-1d1a16?style=flat-square&logo=googlegemini&logoColor=efe6d6&labelColor=12100d)
![Vanilla JS](https://img.shields.io/badge/Frontend-vanilla_JS-1d1a16?style=flat-square&logo=javascript&logoColor=efe6d6&labelColor=12100d)
![License](https://img.shields.io/badge/License-MIT-d9875c?style=flat-square&labelColor=12100d)

<br/>

<img src="docs/assets/app-chat.png" alt="EmotionEcho call screen: your tile, your buddy's tile, and the conversation drawer" width="100%"/>

<sub>A session in chat-only mode. With the camera on, the left tile shows your video and a live mood chip.</sub>

</div>

<br/>

## Contents

- [How it works](#how-it-works)
- [What a session feels like](#what-a-session-feels-like)
- [Architecture](#architecture)
- [Getting started](#getting-started)
- [API](#api)
- [Project structure](#project-structure)
- [Roadmap](#roadmap)
- [Use it responsibly](#use-it-responsibly)

<br/>

## How it works

Every 10 seconds during a session, the browser sends one camera frame (and, if the mic is on, a short audio clip) to the backend. Two models read them, the readings are fused into a single mood, and that mood is passed along with your message to the conversational agent.

| Signal | Model | Trained on | Output |
| :-- | :-- | :-- | :-- |
| **Face** | Vision Transformer (`google/vit-base-patch16-224`), fine-tuned | FER2013 | 7 emotions |
| **Voice** | Compact CNN on log-mel spectrograms | RAVDESS | 8 emotions, mapped onto the face labels |
| **Fusion** | Weighted late fusion: 0.75 face, 0.25 voice | — | one mood with a confidence |
| **Conversation** | Gemini (`gemini-2.5-flash`, with fallbacks) | — | a reply in your buddy's voice |

The pipeline is deliberately cautious, because a wrong read is worse than no read:

- **No face, no guess.** If no face is found in the frame, the read is skipped and the mood chip says so, rather than showing a stale or invented emotion.
- **Silence gate.** Near-silent mic clips are ignored instead of being classified as an emotion.
- **Matched preprocessing.** Frames are converted to grayscale and cropped to the face so they look like the FER2013 images the model learned from.
- **Smoothing.** The mood shown is a confidence-weighted blend of the last three reads, and anything below 40% confidence isn't counted.
- **Words count too.** If you *say* you're struggling or feeling better, that is taken into account alongside what the sensors report.

<br/>

## What a session feels like

1. **Pick a buddy.** Six buddies (Max, Sam, Leo, Mia, Jay, Ava), each with their own way of talking. Setup also checks your camera and mic up front, so the first session isn't interrupted by permission prompts.
2. **Start a session.** Your buddy says hello. With camera access you get live mood reads; without it, the session falls back to chat only.
3. **Talk.** Replies are shaped by your mood and how it is trending, and can be spoken aloud with lip-synced animation.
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
    subgraph Browser["Browser · vanilla JS"]
        CAM["Camera frame<br/>every 10s"]
        MIC["Mic clip<br/>(optional)"]
        UI["Call screen<br/>avatar · chat · wrap-up"]
    end

    subgraph API["FastAPI backend"]
        RT["/emotion/realtime"]
        CHAT["/chat/message"]
        WRAP["/chat/wrapup"]
        SESS[("Session state<br/>smoothing · low point<br/>feeling-better")]
    end

    subgraph ML["ML pipeline · PyTorch"]
        FACE["Face<br/>ViT · FER2013"]
        AUD["Voice<br/>CNN on mel · RAVDESS"]
        FUSE{"Weighted fusion<br/>0.75 / 0.25"}
    end

    LLM["Gemini agent"]

    CAM --> RT
    MIC --> RT
    RT --> FACE --> FUSE
    RT --> AUD --> FUSE
    FUSE --> SESS
    UI -- message --> CHAT
    SESS --> CHAT --> LLM
    SESS --> WRAP --> LLM
    LLM -- reply --> UI
```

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

Open **http://localhost:5500**. Onboarding runs the first time.

> If you run the backend on a port other than 8000, point the frontend at it from the browser console:
> `localStorage.setItem('ee_api_base', 'http://localhost:8010')`

<br/>

## API

| Method | Endpoint | What it does |
| :-- | :-- | :-- |
| `GET` | `/health` | Liveness check, with whether the models and the agent are ready |
| `POST` | `/emotion/realtime` | One frame (+ optional audio clip) → fused, smoothed mood for the session |
| `POST` | `/emotion/detect` | One-off emotion detection without session state |
| `POST` | `/chat/message` | Your message + session mood → buddy's reply, with the feeling-better signal |
| `POST` | `/chat/wrapup` | Ends a session → summary (start/end mood, mix, counts) and a closing note |

Interactive docs are served at `/docs` while the backend is running.

<br/>

## Project structure

```
emotion-echo/
├── backend/
│   ├── main.py                 FastAPI app, CORS, health
│   ├── config.py               settings from .env
│   ├── api/                    emotion + chat routes
│   ├── services/
│   │   ├── ml_service.py       loads models, runs inference
│   │   ├── session_service.py  smoothing, low point, feeling-better, summary
│   │   └── agent_service.py    Gemini prompts, buddy personalities, wrap-up note
│   └── models/schemas.py       response models
├── ml/
│   ├── models/                 face (ViT), audio (CNN), fusion definitions
│   ├── preprocessing/          face crop + grayscale, mel spectrograms
│   ├── training/               training scripts
│   └── predict_*.py            inference entry points
└── frontend/
    ├── onboarding.html         name + buddy picker
    ├── index.html              call screen
    ├── profile.html            stats, session history, settings
    ├── css/theme.css           design tokens
    └── js/                     camera, voice, avatar, chat, buddies, profile
```

<br/>

## Roadmap

EmotionEcho is being built as a 16-day project.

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
- [ ] **Day 17:** deploy for free (frontend on Vercel, backend on a Hugging Face Space)
- [ ] **Day 18:** test the live app on real devices, fix what turns up, launch

<br/>

## Use it responsibly

EmotionEcho is a companion, **not a medical device and not a therapist.** Reading emotions from faces and voices is imperfect. It varies with lighting, camera angle, accent and culture, and the models here can and will be wrong. Nothing it says is a diagnosis.

Camera frames and audio clips are written to a temporary file only long enough to run the models, then deleted. They are never stored. Your messages are sent to Google's Gemini API to generate replies.

**If you're in crisis or thinking about harming yourself, please reach out to someone now.** In the US, call or text **988**. In the UK and Ireland, call Samaritans at **116 123**. Elsewhere, [findahelpline.com](https://findahelpline.com) lists free, confidential services in your country.

<br/>

<div align="center">
<sub>MIT License · © 2025 sa-wasay125</sub>
</div>

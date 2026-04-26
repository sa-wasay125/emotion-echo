<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f0c29,50:302b63,100:24243e&height=200&section=header&text=EmotionEcho&fontSize=70&fontColor=ffffff&fontAlignY=35&desc=Real-Time%20Multimodal%20Conversational%20AI%20Companion&descAlignY=55&descColor=c9b8ff" />

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Gemini](https://img.shields.io/badge/Gemini_AI-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://deepmind.google/technologies/gemini/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)

> **Beyond emotion detection — an agentic AI system that listens,**
> **understands, and responds like a companion.**

</div>

---

## 🧠 What is EmotionEcho?

Most emotion AI systems **detect and stop**. EmotionEcho **detects and responds.**

It reads your emotional state in real time through your **face and voice**, fuses
both signals through a trained **multimodal MLP**, then engages you in a genuine
empathetic conversation via a **Gemini-powered agent** — adapting its tone and
strategy dynamically until your emotional state actually improves.

If you're **sad** → it comforts.
If you're **anxious** → it grounds you.
If you're **stressed** → it reframes.
If you're **happy** → it celebrates with you.

This is not a chatbot with emotion labels. This is a **closed-loop agentic
system** where perception, reasoning, and response work together continuously.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      EmotionEcho System                          │
│                                                                 │
│  ┌──────────────────┐         ┌──────────────────┐             │
│  │   Webcam Input   │         │  Microphone Input │             │
│  └────────┬─────────┘         └────────┬──────────┘             │
│           │                            │                         │
│           ▼                            ▼                         │
│  ┌──────────────────┐         ┌──────────────────┐             │
│  │  Face Emotion    │         │  Audio Emotion    │             │
│  │  ViT Model       │         │  Wav2Vec2 Model   │             │
│  │  (google/vit-    │         │  (facebook/       │             │
│  │  base-patch16)   │         │  wav2vec2-base)   │             │
│  │                  │         │                   │             │
│  │  7 emotions      │         │  8 emotions       │             │
│  │  → probs [7]     │         │  → probs [7]      │             │
│  └────────┬─────────┘         └────────┬──────────┘             │
│           │                            │                         │
│           └──────────────┬─────────────┘                         │
│                          ▼                                       │
│              ┌───────────────────────┐                           │
│              │   Fusion MLP Layer    │                           │
│              │  Input: [7] + [7] = 14│                           │
│              │  Hidden: 64 → 32      │                           │
│              │  Output: 7 emotions   │                           │
│              │  + confidence score   │                           │
│              └───────────┬───────────┘                           │
│                          │                                       │
│                          ▼                                       │
│              ┌───────────────────────┐                           │
│              │    Gemini Agent       │                           │
│              │  Conversational       │                           │
│              │  Reasoning Backbone   │                           │
│              │  + Session Memory     │                           │
│              │  + Strategy Adaptation│                           │
│              └───────────┬───────────┘                           │
│                          │                                       │
│                          ▼                                       │
│              ┌───────────────────────┐                           │
│              │   FastAPI Backend     │                           │
│              │   REST Endpoints      │                           │
│              │   Real-time inference │                           │
│              └───────────────────────┘                           │
└─────────────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

| Feature | Description |
|--------|-------------|
| 🎭 **Vision Transformer** | ViT fine-tuned on face emotion data — 7 emotion classes |
| 🎙️ **Wav2Vec2 Audio** | Speech emotion recognition across 8 emotional states |
| 🔀 **Fusion MLP** | Custom neural network combining face + audio probabilities |
| 🤖 **Gemini Agent** | Conversational backbone with session memory and dynamic strategy |
| 🔄 **Closed-Loop** | Re-detects emotion after each response, adjusts accordingly |
| 🛡️ **Responsible AI** | Signal validation before triggering responses |
| ⚡ **Low Latency** | Sub-300ms end-to-end response time |

---

## 📊 Results

```
Emotion Classification Accuracy : 87%
Emotional States Detected        : 7
  → Angry · Disgust · Fear · Happy · Sad · Surprise · Neutral
End-to-End Response Latency     : < 300ms
Fusion Architecture             : FusionMLP (14 → 64 → 32 → 7)
Models Used                     : ViT (face) + Wav2Vec2 (audio)
```

---

## 🛠️ Tech Stack

| Layer | Technology | Detail |
|-------|-----------|--------|
| **Face Model** | ViT (`google/vit-base-patch16-224`) | Fine-tuned, 7-class emotion |
| **Audio Model** | Wav2Vec2 (`facebook/wav2vec2-base`) | Fine-tuned, 8-class emotion |
| **Fusion** | Custom FusionMLP (PyTorch) | Concatenates face + audio probs |
| **Agent** | Gemini API | Conversational reasoning + memory |
| **Backend** | FastAPI | REST inference endpoints |
| **ML Libs** | HuggingFace Transformers, PyTorch | Model loading + inference |
| **Environment** | Python 3.9+, Conda | Dependency management |

---

## 📁 Project Structure

```
emotion-echo/
│
├── backend/                  # FastAPI application
├── frontend/                 # User interface
├── ml/
│   ├── face_model/           # ViT face emotion model
│   ├── audio_model/          # Wav2Vec2 audio emotion model
│   └── fusion_model/
│       └── fusion_model.py   # FusionMLP — combines both modalities
├── deployment/               # Deployment configs
├── docs/                     # Documentation
├── scripts/
│   ├── train_face.py         # ViT training script
│   ├── train_audio_simple.py # Wav2Vec2 training
│   ├── train_audio_continue.py
│   └── train_fusion.py       # Fusion MLP training
└── tests/                    # Test suite
```

---

## 🚀 Getting Started

### Prerequisites

```bash
# Python 3.9+ required
conda create -n ee python=3.9
conda activate ee
```

### Installation

```bash
git clone https://github.com/sa-wasay125/emotion-echo.git
cd emotion-echo
pip install -r requirements.txt
```

### Environment Setup

```bash
cp .env.example .env
# Add your Gemini API key:
# GEMINI_API_KEY=your_key_here
```

### Run

```bash
uvicorn backend.main:app --reload
# Docs at: http://localhost:8000/docs
```

---

## 🧩 How the Agentic Loop Works

```
1. PERCEIVE  → Webcam captures face frame + mic captures audio
2. INFER     → ViT classifies face emotion (7 classes, softmax probs)
               Wav2Vec2 classifies audio emotion (8 classes, softmax probs)
3. FUSE      → FusionMLP concatenates [face_probs(7) + audio_probs(7)]
               → outputs unified emotion + confidence score
4. REASON    → Gemini agent receives fused emotion + session memory
5. RESPOND   → Empathetic, context-aware response generated
6. RE-DETECT → Loop restarts, emotion re-evaluated after response
7. ADAPT     → Agent adjusts strategy based on trajectory shift
```

---

## 🛡️ Responsible AI Design

- **Signal Validation** — Conflicting face/audio signals resolved by FusionMLP before triggering responses
- **Negative State Guardrails** — Agent designed to never reinforce or amplify distress
- **Confidence Gating** — Low-confidence predictions flagged before agent acts on them
- **Grounded Responses** — Empathetic without overstepping into clinical advice

---

## 🗺️ Roadmap

- [x] ViT face emotion model (7 classes)
- [x] Wav2Vec2 audio emotion model (8 classes)
- [x] FusionMLP multimodal integration
- [x] Gemini conversational agent
- [x] FastAPI REST backend
- [x] Session memory + trajectory tracking
- [ ] EmotionEcho v2 — expanded to 12 emotional states
- [ ] Web UI dashboard with real-time emotion visualization
- [ ] Mobile support

---

## 👤 Author

**Abdul Syed** — Full Stack AI Engineer

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/wasay-syed/)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/sa-wasay125)

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:24243e,50:302b63,100:0f0c29&height=100&section=footer" />
</div>

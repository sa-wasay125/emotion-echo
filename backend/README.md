# EmotionEcho Backend

FastAPI backend for multimodal emotion detection and empathetic AI conversation.

## 🎯 Features

- **Emotion Detection**: Analyze emotions from face images and voice audio
- **AI Agent**: Empathetic conversational agent using Claude
- **Session Management**: Track emotional progress over conversations
- **Multimodal Fusion**: Combine face + audio for more accurate detection

---

## 📦 Installation

### 1. Install Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Install ML Dependencies

```bash
cd ../ml
pip install -r requirements.txt
cd ../backend
```

### 3. Configure Environment

```bash
# Copy example env file
cp .env.example .env

# Edit .env and add your API keys
nano .env  # or use any editor
```

**Required:**
- `ANTHROPIC_API_KEY` - Get from [https://console.anthropic.com/](https://console.anthropic.com/)

---

## 🚀 Quick Start

### Run the Server

```bash
# From backend/ directory
python main.py

# Or with uvicorn
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Server will start at: `http://localhost:8000`

### Access API Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## 📡 API Endpoints

### Health Check

```bash
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "app_name": "EmotionEcho",
  "version": "1.0.0",
  "ml_models_loaded": true,
  "agent_available": true
}
```

### Emotion Detection

```bash
POST /emotion/detect
Content-Type: multipart/form-data

face_image: [JPG/PNG file]
audio_file: [WAV/MP3 file]
```

**Response:**
```json
{
  "success": true,
  "emotion": "happy",
  "confidence": 0.97,
  "mode": "fusion",
  "face_emotion": "happy",
  "face_confidence": 0.99,
  "audio_emotion": "happy",
  "audio_confidence": 0.85,
  "probabilities": {
    "happy": 0.97,
    "neutral": 0.02,
    "sad": 0.01
  }
}
```

### Create Session

```bash
POST /chat/session/create
Content-Type: application/json

{
  "user_id": "optional_user_id"
}
```

**Response:**
```json
{
  "session_id": "uuid-here",
  "message": "Session created successfully"
}
```

### Multimodal Interaction (Main Endpoint)

```bash
POST /chat/multimodal
Content-Type: multipart/form-data

session_id: "uuid-here"
user_message: "I'm feeling overwhelmed" (optional)
face_image: [JPG/PNG file] (optional)
audio_file: [WAV/MP3 file] (optional)
```

**Response:**
```json
{
  "session_id": "uuid-here",
  "emotion": "sad",
  "confidence": 0.89,
  "emotion_mode": "fusion",
  "agent_message": "I can hear that you're feeling overwhelmed...",
  "should_continue": true,
  "sentiment_improved": false,
  "message_count": 3,
  "emotion_trend": "stable"
}
```

---

## 🏗️ Project Structure

```
backend/
├── main.py                  # FastAPI app entry point
├── config.py                # Configuration & settings
├── requirements.txt         # Dependencies
│
├── api/
│   ├── __init__.py
│   ├── emotion.py          # Emotion detection endpoints
│   └── chat.py             # Chat & AI agent endpoints
│
├── services/
│   ├── __init__.py
│   ├── ml_service.py       # ML model inference
│   ├── agent_service.py    # AI agent (Claude)
│   └── session_service.py  # Session management
│
├── models/
│   ├── __init__.py
│   └── schemas.py          # Pydantic models
│
├── utils/
│   ├── __init__.py
│   └── file_handler.py     # File upload handling
│
└── temp_uploads/           # Temporary file storage
```

---

## 🔧 Configuration

Edit `.env` to customize:

### API Keys
- `ANTHROPIC_API_KEY` - Claude API key (required)
- `OPENAI_API_KEY` - GPT API key (optional)

### ML Models
- `ML_PATH` - Path to ml/ folder
- `FACE_MODEL`, `AUDIO_MODEL`, `FUSION_MODEL` - Model file paths

### Agent Settings
- `AGENT_MODEL` - Claude model version
- `AGENT_MAX_TOKENS` - Max response length
- `AGENT_TEMPERATURE` - Response creativity (0-1)

### Session Settings
- `SESSION_TIMEOUT` - Session expiry (seconds)
- `MAX_CONVERSATION_LENGTH` - Max messages per session

---

## 🧪 Testing

### Test Emotion Detection

```bash
curl -X POST "http://localhost:8000/emotion/detect" \
  -F "face_image=@test_face.jpg" \
  -F "audio_file=@test_audio.wav"
```

### Test Health

```bash
curl http://localhost:8000/health
```

### Test with Python

```python
import requests

# Create session
response = requests.post("http://localhost:8000/chat/session/create")
session_id = response.json()["session_id"]

# Multimodal interaction
files = {
    'face_image': open('face.jpg', 'rb'),
    'audio_file': open('audio.wav', 'rb')
}
data = {
    'session_id': session_id,
    'user_message': 'I need someone to talk to'
}

response = requests.post(
    "http://localhost:8000/chat/multimodal",
    files=files,
    data=data
)

print(response.json())
```

---

## 📝 Development

### Run with Auto-reload

```bash
uvicorn main:app --reload
```

### View Logs

Logs are printed to console with colored output.

### Add New Endpoints

1. Create route in `api/emotion.py` or `api/chat.py`
2. Add Pydantic models in `models/schemas.py`
3. Router is auto-included in `main.py`

---

## 🚀 Deployment

### Production Settings

In `.env`:
```bash
DEBUG=False
CORS_ORIGINS=["https://your-frontend-domain.com"]
```

### Run with Gunicorn

```bash
pip install gunicorn
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

### Docker (Optional)

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## 🔒 Security

- API keys in `.env` (never commit!)
- File size limits enforced
- CORS configured for allowed origins
- Session timeout to prevent memory leaks
- Temp file cleanup after each request

---

## 🐛 Troubleshooting

### ML Models Not Loading

**Error:** `ML models not loaded`

**Fix:**
```bash
# Check ML path is correct
ls ../ml/models/

# Ensure model files exist
ls ../ml/models/*/best_model.pth
```

### Agent Not Available

**Error:** `Agent service unavailable`

**Fix:**
- Check `ANTHROPIC_API_KEY` in `.env`
- Verify API key is valid: https://console.anthropic.com/

### Import Errors

**Error:** `ModuleNotFoundError`

**Fix:**
```bash
# Install all dependencies
pip install -r requirements.txt
cd ../ml && pip install -r requirements.txt
```

---

## 📞 Support

**ML Issues:** Check `ml/README.md`  
**API Documentation:** http://localhost:8000/docs  
**Logs:** Console output (check for errors)

---

## ✅ Checklist Before Running

- [ ] Installed backend dependencies
- [ ] Installed ML dependencies
- [ ] Created `.env` from `.env.example`
- [ ] Added ANTHROPIC_API_KEY to `.env`
- [ ] ML models exist in `../ml/models/`
- [ ] Created `temp_uploads/` folder

---

**Backend is ready! Start the server and test the endpoints.** 🚀
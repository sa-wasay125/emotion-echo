"""
ML Inference Service
Wraps the ML models for emotion detection.
"""

import sys
from pathlib import Path
from typing import Dict, Optional
from loguru import logger

from backend.config import settings

# Add ML folder to Python path
ml_path = Path.cwd() / settings.ML_PATH
logger.debug(f"ML path: {ml_path}, exists: {ml_path.exists()}")
sys.path.insert(0, str(ml_path))

try:
    from predict_fusion import predict_fusion_emotion, FusionEmotionPredictor  # type: ignore
    from predict_face import predict_face_emotion  # type: ignore
    from predict_audio import predict_audio_emotion  # type: ignore
    ML_AVAILABLE = True
except ImportError as e:
    logger.error(f"Failed to import ML modules: {e}")
    ML_AVAILABLE = False

# Shared emotion labels (fusion model)
EMOTION_LABELS = ['angry', 'disgust', 'fearful', 'happy', 'neutral', 'sad', 'surprised']


class MLService:
    """Service for ML emotion detection."""

    def __init__(self):
        self.predictor = None
        self.models_loaded = False

        if ML_AVAILABLE:
            self._load_models()

    def _load_models(self):
        """Load ML models on initialization."""
        try:
            logger.info("Loading ML models...")

            self.predictor = FusionEmotionPredictor(
                face_model_path=str(ml_path / settings.FACE_MODEL),
                audio_model_path=str(ml_path / settings.AUDIO_MODEL),
                fusion_model_path=str(ml_path / settings.FUSION_MODEL)
            )

            self.models_loaded = True
            logger.info("✓ ML models loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load ML models: {e}")
            self.models_loaded = False

    def predict(
        self,
        face_path=None,
        audio_path=None
    ) -> Dict:
        """
        Primary predict method called by emotion.py endpoints.
        Accepts raw string paths. Adds safety normalization on the result.
        """
        raw = self.predict_emotion(
            face_path=Path(face_path) if face_path else None,
            audio_path=Path(audio_path) if audio_path else None,
        )
        return self._normalize_result(raw)

    def _normalize_result(self, result: Dict) -> Dict:
        """
        Ensure the result dict always has valid emotion + confidence values.
        Guards against the fusion model returning None for emotion/confidence.
        """
        if not result.get('success', False):
            # Propagate error as neutral so the frontend does not break
            return {
                'success': False,
                'emotion': 'neutral',
                'confidence': 0.0,
                'error': result.get('error', 'Unknown error'),
                'no_face': bool(result.get('no_face')),
            }

        emotion = result.get('emotion')
        confidence = result.get('confidence')

        # If emotion is None but probabilities exist, derive from them
        if emotion is None:
            probs = result.get('probabilities', {})
            if probs:
                emotion = max(probs, key=probs.get)
                confidence = probs[emotion]
            else:
                emotion = 'neutral'
                confidence = 0.0

        # If confidence is still None, default to 0
        if confidence is None:
            confidence = 0.0

        # Clamp confidence to [0, 1]
        confidence = max(0.0, min(1.0, float(confidence)))

        # Ensure emotion is a known label
        if emotion not in EMOTION_LABELS:
            logger.warning(f"Unknown emotion label '{emotion}', defaulting to neutral")
            emotion = 'neutral'

        result['emotion'] = emotion
        result['confidence'] = confidence
        return result

    def predict_emotion(
        self,
        face_path: Optional[Path] = None,
        audio_path: Optional[Path] = None
    ) -> Dict:
        """Predict emotion from face and/or audio."""
        if not self.models_loaded:
            return {
                'success': False,
                'error': 'ML models not loaded'
            }

        if not face_path and not audio_path:
            return {
                'success': False,
                'error': 'At least one input (face or audio) required'
            }

        try:
            result = self.predictor.predict(
                face_path=str(face_path) if face_path else None,
                audio_path=str(audio_path) if audio_path else None
            )

            logger.info(
                f"Emotion detected: {result.get('emotion')} "
                f"({result.get('confidence', 0):.2%} confidence)"
            )

            return result

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return {
                'success': False,
                'error': f'Prediction failed: {str(e)}'
            }

    def predict_face_only(self, face_path: Path) -> Dict:
        """Predict emotion from face only."""
        if not self.models_loaded:
            return {'success': False, 'error': 'Models not loaded'}
        try:
            result = predict_face_emotion(str(face_path))
            return result
        except Exception as e:
            return {'success': False, 'error': str(e)}

    def predict_audio_only(self, audio_path: Path) -> Dict:
        """Predict emotion from audio only."""
        if not self.models_loaded:
            return {'success': False, 'error': 'Models not loaded'}
        try:
            result = predict_audio_emotion(str(audio_path))
            return result
        except Exception as e:
            return {'success': False, 'error': str(e)}

    def is_ready(self) -> bool:
        """Check if ML service is ready."""
        return ML_AVAILABLE and self.models_loaded


# Global ML service instance
ml_service = MLService()

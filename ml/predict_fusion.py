"""
Fusion Emotion Prediction - FIXED VERSION
Ensures valid emotion output always.
"""

import torch
import sys
import os
from pathlib import Path

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing.face_preprocess import FacePreprocessor
from preprocessing.audio_preprocess import AudioPreprocessor
from models.face_model.face_model import FaceEmotionModel
from models.audio_model.audio_model_simple import SimpleAudioEmotionModel
from models.fusion_model.fusion_model import FusionMLP


class FusionEmotionPredictor:
    EMOTIONS = ['angry', 'disgust', 'fearful', 'happy', 'neutral', 'sad', 'surprised']

    FACE_TO_SHARED = {
        0: 0, 1: 1, 2: 2, 3: 3,
        4: 5, 5: 6, 6: 4
    }

    AUDIO_TO_SHARED = {
        0: 4, 1: 4, 2: 3, 3: 5,
        4: 0, 5: 2, 6: 1, 7: 6
    }

    # Late-fusion weights. The bundled fusion MLP was probed and found to return the
    # face argmax regardless of audio, with saturated (~0.99) confidence even for
    # weak inputs, so live inference blends the calibrated per-modality probabilities
    # instead: face dominates (stronger, validated model); voice decides close calls.
    # Voice only nudges the face read: tested live, the voice model calls ordinary speech
    # (and other people talking in the room) 'disgust' at up to 97%, which used to win.
    FACE_WEIGHT = 0.85
    AUDIO_WEIGHT = 0.15

    def __init__(self, face_model_path, audio_model_path, fusion_model_path, device='cpu',
                 fusion_strategy='weighted', require_face=True):
        self.device = device
        self.fusion_strategy = fusion_strategy   # 'weighted' (default) | 'mlp'
        # Live webcam: a frame with no detectable face is not an emotion reading.
        self.require_face = require_face

        self.face_preprocessor = FacePreprocessor()
        self.audio_preprocessor = AudioPreprocessor(target_sr=16000, duration=3.0)

        # Load models
        face_ckpt = torch.load(face_model_path, map_location=device)
        # Full checkpoint below, so skip downloading ImageNet weights (identical outputs, faster start).
        self.face_model = FaceEmotionModel(num_classes=face_ckpt['num_classes'], load_pretrained=False)
        self.face_model.load_state_dict(face_ckpt['model_state_dict'])
        self.face_model.to(device).eval()

        audio_ckpt = torch.load(audio_model_path, map_location=device)
        self.audio_model = SimpleAudioEmotionModel(
            num_classes=audio_ckpt['num_classes'],
            n_mels=audio_ckpt.get('n_mels', 128)
        )
        self.audio_model.load_state_dict(audio_ckpt['model_state_dict'])
        self.audio_model.to(device).eval()

        self.fusion_model = FusionMLP.load_model(fusion_model_path, device=device)
        self.fusion_model.to(device)

    def remap_probs(self, probs, mapping):
        shared = torch.zeros(1, 7)
        for src_idx, dst_idx in mapping.items():
            if src_idx < probs.shape[1]:
                shared[0, dst_idx] += probs[0, src_idx]

        # Normalize safely
        total = shared.sum(dim=1, keepdim=True)
        total[total == 0] = 1.0
        return shared / total

    def safe_index(self, pred_idx, probs):
        """Ensure valid index always"""
        if pred_idx is None:
            return torch.argmax(probs, dim=1).item()

        if isinstance(pred_idx, torch.Tensor):
            idx = pred_idx.item()
        else:
            idx = int(pred_idx)

        if idx < 0 or idx >= len(self.EMOTIONS):
            idx = torch.argmax(probs, dim=1).item()

        return idx

    def predict(self, face_path=None, audio_path=None):
        try:
            face_probs = None
            audio_probs = None
            face_detected = None
            face_result = {}
            audio_result = {}

            # Face
            if face_path:
                face_tensor = self.face_preprocessor.preprocess_image(face_path)
                face_detected = bool(self.face_preprocessor.last_face_detected)
                if face_tensor is not None and self.require_face and not face_detected:
                    logger.debug("Fusion: no face in frame — face read skipped: {}", face_path)
                    face_tensor = None
                if face_tensor is not None:
                    face_tensor = face_tensor.unsqueeze(0).to(self.device)

                    with torch.no_grad():
                        logits = self.face_model(face_tensor)
                        probs = torch.softmax(logits, dim=1)
                        face_probs = self.remap_probs(probs, self.FACE_TO_SHARED)

                        conf, idx = torch.max(face_probs, dim=1)
                        face_result = {
                            'emotion': self.EMOTIONS[idx.item()],
                            'confidence': conf.item()
                        }

            # Audio
            if audio_path:
                audio_wave = self.audio_preprocessor.preprocess_audio(audio_path, augment=False)
                if audio_wave is None:
                    logger.debug(
                        "Fusion: audio skipped (silent / no speech) — using face only: {}",
                        audio_path,
                    )
                if audio_wave is not None:
                    if audio_wave.dim() == 2:
                        audio_wave = audio_wave.squeeze(0)

                    audio_wave = audio_wave.unsqueeze(0).to(self.device)

                    with torch.no_grad():
                        logits = self.audio_model(audio_wave)
                        probs = torch.softmax(logits, dim=1)
                        audio_probs = self.remap_probs(probs, self.AUDIO_TO_SHARED)

                        conf, idx = torch.max(audio_probs, dim=1)
                        audio_result = {
                            'emotion': self.EMOTIONS[idx.item()],
                            'confidence': conf.item()
                        }

            # Fusion logic
            if face_probs is not None and audio_probs is not None:
                if self.fusion_strategy == 'mlp':
                    pred_idx, conf, probs = self.fusion_model.predict(face_probs, audio_probs)
                else:
                    probs = self.FACE_WEIGHT * face_probs + self.AUDIO_WEIGHT * audio_probs
                    conf, pred_idx = torch.max(probs, dim=1)
                mode = 'fusion'

            elif face_probs is not None:
                probs = face_probs
                conf, pred_idx = torch.max(probs, dim=1)
                mode = 'face_only'

            elif audio_probs is not None and face_detected is False:
                # Camera on but nobody in view: the voice heard may not even be the user's.
                return {'success': False, 'error': 'No face in view', 'no_face': True}

            elif audio_probs is not None:
                probs = audio_probs
                conf, pred_idx = torch.max(probs, dim=1)
                mode = 'audio_only'

            else:
                if face_detected is False:
                    return {'success': False, 'error': 'No face in view', 'no_face': True}
                return {'success': False, 'error': 'No valid inputs'}

            # 🔥 FIXED PART
            idx = self.safe_index(pred_idx, probs)
            emotion = self.EMOTIONS[idx]

            confidence = conf.item() if isinstance(conf, torch.Tensor) else float(conf)

            prob_dict = {
                self.EMOTIONS[i]: float(probs[0][i].item())
                for i in range(len(self.EMOTIONS))
            }

            return {
                'success': True,
                'emotion': emotion,
                'confidence': confidence,
                'probabilities': prob_dict,
                'face_emotion': face_result.get('emotion'),
                'face_confidence': face_result.get('confidence'),
                'audio_emotion': audio_result.get('emotion'),
                'audio_confidence': audio_result.get('confidence'),
                'mode': mode,
                'face_detected': face_detected,
                'error': None
            }

        except Exception as e:
            return {
                'success': False,
                'error': f'Fusion prediction failed: {str(e)}'
            }


# Global instance
_predictor = None


def predict_fusion_emotion(face_path=None, audio_path=None,
                          face_model='models/face_model/best_model.pth',
                          audio_model='models/audio_model/best_model.pth',
                          fusion_model='models/fusion_model/best_model.pth'):

    global _predictor

    if _predictor is None:
        _predictor = FusionEmotionPredictor(
            face_model, audio_model, fusion_model
        )

    return _predictor.predict(face_path, audio_path)
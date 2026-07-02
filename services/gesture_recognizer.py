"""MediaPipe hand landmark extraction and Random Forest prediction."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

import cv2
import joblib
import numpy as np

from config import HAND_LANDMARKER_MODEL
from services.mediapipe_hands import HandLandmarkExtractor


class GestureRecognizer:
    """Extracts 63-d hand features and predicts sign labels."""

    NUM_LANDMARKS = 21
    FEATURES_PER_LANDMARK = 3

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self._model = None
        self._hands = HandLandmarkExtractor(HAND_LANDMARKER_MODEL)

    def load_model(self) -> bool:
        """Load trained classifier from disk."""
        if not self.model_path.exists():
            return False
        self._model = joblib.load(self.model_path)
        return True

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    def extract_features_from_bgr(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Detect one hand and return 63 features, or None if no hand."""
        return self._hands.extract_from_bgr(frame_bgr)

    def predict_from_frame(self, frame_bgr: np.ndarray) -> dict:
        """Predict sign label and confidence from a BGR image."""
        if not self.model_loaded and not self.load_model():
            return {
                "success": False,
                "error": "Model not trained. Run train_model.py or use the Train page.",
                "label": None,
                "confidence": 0.0,
            }

        features = self.extract_features_from_bgr(frame_bgr)
        if features is None:
            return {
                "success": False,
                "error": "No hand detected. Show one hand clearly to the camera.",
                "label": None,
                "confidence": 0.0,
            }

        X = features.reshape(1, -1)
        label = self._model.predict(X)[0]
        proba = self._model.predict_proba(X)[0]
        confidence = float(np.max(proba) * 100)
        return {
            "success": True,
            "error": None,
            "label": str(label),
            "confidence": round(confidence, 2),
        }

    def predict_from_base64(self, image_b64: str) -> dict:
        """Decode base64 JPEG/PNG and run prediction."""
        try:
            if "," in image_b64:
                image_b64 = image_b64.split(",", 1)[1]
            raw = base64.b64decode(image_b64)
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                return {
                    "success": False,
                    "error": "Invalid image data.",
                    "label": None,
                    "confidence": 0.0,
                }
            return self.predict_from_frame(frame)
        except Exception as exc:
            return {
                "success": False,
                "error": str(exc),
                "label": None,
                "confidence": 0.0,
            }

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()

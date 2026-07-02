"""MediaPipe Tasks API wrapper for hand landmark detection."""

from __future__ import annotations

import ssl
import urllib.request
from pathlib import Path
from typing import List, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


class HandLandmarkExtractor:
    """Detects one hand and returns 21×3 normalized landmarks."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self._landmarker = None

    def _ensure_ready(self) -> None:
        """Load model file and create landmarker on first use."""
        if self._landmarker is not None:
            return
        self._ensure_model_file()
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def _ensure_model_file(self) -> None:
        """Download hand landmarker model if missing."""
        if self.model_path.exists():
            return

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand landmarker model to {self.model_path}...")

        try:
            import certifi

            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()

        try:
            with urllib.request.urlopen(MODEL_URL, context=ctx, timeout=120) as resp:
                self.model_path.write_bytes(resp.read())
            return
        except Exception as first_error:
            try:
                ctx = ssl._create_unverified_context()
                with urllib.request.urlopen(MODEL_URL, context=ctx, timeout=120) as resp:
                    self.model_path.write_bytes(resp.read())
                print("Warning: model downloaded with SSL verification disabled.")
                return
            except Exception:
                raise FileNotFoundError(
                    f"Could not download {self.model_path.name}. "
                    f"Run: python download_model.py\nOriginal error: {first_error}"
                ) from first_error

    @staticmethod
    def landmarks_to_features(landmarks: List) -> np.ndarray:
        """Flatten landmarks to [x0,y0,z0,...,x20,y20,z20]."""
        features = []
        for lm in landmarks:
            features.extend([lm.x, lm.y, lm.z])
        return np.array(features, dtype=np.float32)

    def extract_from_bgr(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Return 63 features from BGR frame, or None if no hand."""
        self._ensure_ready()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.hand_landmarks:
            return None
        return self.landmarks_to_features(result.hand_landmarks[0])

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
